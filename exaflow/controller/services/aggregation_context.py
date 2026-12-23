from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from logging import Logger

import grpc

from exaflow.aggregation_clients.controller_aggregation_client import (
    ControllerAggregationClient,
)
from exaflow.controller import config as controller_config
from exaflow.controller.services.analysis_execution import run_blocking
from exaflow.controller.services.controller_shutdown import SHUTDOWN_CLEANUP_TIMEOUT
from exaflow.controller.services.controller_shutdown import controller_is_shutting_down
from exaflow.controller.services.errors import ControllerShuttingDownError
from exaflow.protos.aggregation_server import aggregation_server_pb2 as agg_pb2


@asynccontextmanager
async def aggregation_context(
    *,
    request_id: str,
    context_id: str,
    num_workers: int,
    task_timeout: float,
    logger: Logger,
) -> AsyncIterator[None]:
    """Configure and clean up an execution-scoped aggregation context.

    Await blocking work with run_blocking so cleanup waits for it on cancellation.
    """
    with ControllerAggregationClient(
        request_id,
        context_id=context_id,
        aggregator_dns=controller_config.aggregation_server.dns,
        max_message_mb=controller_config.grpc.max_message_mb,
    ) as agg_client:
        # Set inside the thread so a cancel during configure still cleans up.
        configured = False
        cleanup_deadline = task_timeout

        def _configure():
            nonlocal configured, cleanup_deadline
            try:
                status = agg_client.configure(
                    num_workers=num_workers,
                    timeout=task_timeout,
                )
            except (grpc.RpcError, ControllerShuttingDownError):
                # The response was lost. This client may still own the
                # context: Cleanup repeats the ownership token sent with
                # Configure, and the server deletes only on a match. A
                # duplicate request's token does not. The server is already
                # slow or gone, so do not wait a second full deadline.
                configured = True
                cleanup_deadline = SHUTDOWN_CLEANUP_TIMEOUT
                raise
            configured = status == agg_pb2.Status.OK
            return status

        try:
            status = await run_blocking(_configure)
            if status != agg_pb2.Status.OK:
                raise RuntimeError(f"AggregationServer refused to configure: {status}")
            logger.debug(f"Aggregation configured: {status}")
            yield
        finally:
            # Clean up only a context this request configured:
            # ALREADY_CONFIGURED means another request with the same id owns
            # it. Runs only after configure/run have finished, including
            # when the request task was cancelled while algorithm.run was
            # still in flight.
            if configured:
                cleanup_timeout = (
                    SHUTDOWN_CLEANUP_TIMEOUT
                    if controller_is_shutting_down()
                    else cleanup_deadline
                )
                cleanup_status = await run_blocking(agg_client.cleanup, cleanup_timeout)
                logger.debug(f"Aggregation cleanup response: {cleanup_status}")
