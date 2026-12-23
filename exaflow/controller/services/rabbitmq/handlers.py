"""Route validated envelopes and execute analyses independently of AMQP subscriptions."""

import asyncio
import copy
import json
import logging
import re
import time
import traceback
from collections import OrderedDict

import aio_pika
from pydantic import BaseModel

from exaflow.algorithms.specifications import AlgorithmType
from exaflow.controller import BACKGROUND_LOGGER_NAME
from exaflow.controller.services import analysis_service
from exaflow.controller.services.api.analysis_request_dtos import AnalysisRequestDTO
from exaflow.controller.services.api.analysis_request_validator import BadRequest
from exaflow.controller.services.errors import ControllerShuttingDownError
from exaflow.controller.services.errors import FlowerCapacityError
from exaflow.controller.services.errors import FlowerExecutionLostError
from exaflow.controller.services.errors import FlowerUnavailableError
from exaflow.controller.services.errors import WorkerTaskTimeoutError
from exaflow.controller.services.errors import WorkerUnresponsiveError
from exaflow.controller.services.rabbitmq.settings import RabbitMQSettings
from exaflow.controller.services.specifications import specifications
from exaflow.controller.worker_client.app import WorkerMessageTooLargeError
from exaflow.data_filters import FilterError
from exaflow.logging_utils import safe_log_value
from exaflow.worker_communication import AnalysisExecutionError
from exaflow.worker_communication import BadUserInput
from exaflow.worker_communication import DataModelUnavailable
from exaflow.worker_communication import DatasetUnavailable
from exaflow.worker_communication import InsufficientDataError

LOGGER = logging.getLogger(BACKGROUND_LOGGER_NAME)
REPLY_CACHE_TTL = 300
REPLY_CACHE_ENTRIES = 128
REPLY_CACHE_BYTES = 64 * 1024 * 1024


def error_summary(exc: Exception) -> str:
    if isinstance(exc, BaseExceptionGroup):
        return error_summary(exc.exceptions[0])
    summary = type(exc).__name__
    if isinstance(exc, aio_pika.exceptions.ChannelClosed):
        # Only broker channel errors carry diagnostic text. DeliveryError includes
        # the published body, and connection errors can contain the AMQP URL.
        details = " ".join(str(arg) for arg in exc.args)
        details = re.sub(r"amqps?://\S+", "<redacted>", details)
        summary += ": " + safe_log_value(details)[:512]
    return summary


class ReplyCache:
    """Best-effort retention of bounded replies for unsettled deliveries."""

    def __init__(self):
        self.entries = OrderedDict()
        self.size = 0

    def discard(self, request_id):
        entry = self.entries.pop(request_id, None)
        if entry is not None:
            self.size -= len(entry[1])

    def prune(self):
        now = time.monotonic()
        for request_id, (expires, _) in list(self.entries.items()):
            if expires <= now:
                self.discard(request_id)

    def get(self, request_id):
        self.prune()
        entry = self.entries.get(request_id)
        return None if entry is None else entry[1]

    def put(self, request_id, body):
        self.prune()
        self.discard(request_id)
        if len(body) > REPLY_CACHE_BYTES:
            return
        self.entries[request_id] = (time.monotonic() + REPLY_CACHE_TTL, body)
        self.size += len(body)
        while len(self.entries) > REPLY_CACHE_ENTRIES or self.size > REPLY_CACHE_BYTES:
            self.discard(next(iter(self.entries)))

    def clear(self):
        self.entries.clear()
        self.size = 0


class FailureDetail(BaseModel):
    code: str
    message: str


class AnalysisReply(BaseModel):
    status: str
    result: object | None = None
    error: FailureDetail | None = None

    def encode(self, max_bytes: int) -> bytes:
        body = self.model_dump_json(exclude_none=True).encode()
        if len(body) > max_bytes:
            body = (
                failure(
                    "result_too_large", "Result exceeds the configured message limit."
                )
                .model_dump_json(exclude_none=True)
                .encode()
            )
        return body


def failure(code: str, message: str) -> AnalysisReply:
    return AnalysisReply(
        status="failed", error=FailureDetail(code=code, message=message)
    )


class AnalysisRouter:
    """Forward by algorithm type and confirm the handoff before acknowledging."""

    def __init__(self, settings: RabbitMQSettings):
        self.settings = settings

    def _destination(self, request: AnalysisRequestDTO):
        algorithm_type = specifications.get_algorithm_type(request.algorithm.name)
        if algorithm_type == AlgorithmType.EXAREME3:
            return self.settings.native_queue
        if algorithm_type == AlgorithmType.FLOWER:
            return self.settings.flower_queue
        raise KeyError(algorithm_type)

    async def forward(self, request: AnalysisRequestDTO, message, channel):
        try:
            destination = self._destination(request)
        except KeyError:
            return failure("BadRequest", "Algorithm is unknown or disabled.")

        try:
            forwarded = copy.copy(message)
            forwarded.delivery_mode = aio_pika.DeliveryMode.PERSISTENT
            # The controller publishes under its own broker identity.
            forwarded.user_id = None
            await channel.default_exchange.publish(
                forwarded,
                routing_key=destination,
                mandatory=True,
                timeout=self.settings.publish_timeout,
            )
        except Exception as exc:
            # A timeout may already have delivered the request. Retry only the reply.
            LOGGER.warning("RabbitMQ forwarding failed (%s)", error_summary(exc))
            return failure(
                "analysis_forwarding_failed", "Could not confirm analysis routing."
            )
        return None


class AnalysisExecutor:
    """Keep running work and unsettled replies across subscription reconnects."""

    def __init__(self, backend: AlgorithmType, max_result_bytes: int):
        self.backend = backend
        self.max_result_bytes = max_result_bytes
        self.executions: dict[str, asyncio.Task] = {}
        self.completed = ReplyCache()
        self.closed = False

    @property
    def active_jobs(self):
        return sum(not task.done() for task in self.executions.values())

    def close(self):
        self.closed = True
        self.completed.clear()
        return self.executions.values()

    def release(self, request_id, execution):
        def forget(task):
            if self.executions.get(request_id) is task:
                self.executions.pop(request_id)
            if not task.cancelled():
                task.exception()

        if execution.done():
            forget(execution)
        else:
            execution.add_done_callback(forget)

    async def dispatch(self, request, *, redelivered, limit, stopping):
        spec = specifications.enabled_algorithms.get(request.algorithm.name)
        if spec and spec.type != self.backend:
            reply = failure("BadRequest", "Algorithm sent to the wrong executor queue.")
            return None, reply.encode(self.max_result_bytes)
        request_id = request.request_id
        # A cancelled delivery can leave its shielded execution running.
        while request_id not in self.executions:
            running = {task for task in self.executions.values() if not task.done()}
            if len(running) < limit:
                break
            await asyncio.wait(running, return_when=asyncio.FIRST_COMPLETED)
            if stopping.is_set():
                raise ControllerShuttingDownError()
        execution = self.executions.get(request_id)
        if execution is None and redelivered:
            body = self.completed.get(request_id)
            if body is not None:
                return None, body
        if execution is None:
            execution = asyncio.create_task(
                self._execute_reply(request), name="queued-analysis"
            )
            self.executions[request_id] = execution
        return execution, None

    async def _execute_reply(self, request):
        body = (await self._execute(request)).encode(self.max_result_bytes)
        if not self.closed:
            self.completed.put(request.request_id, body)
        return body

    async def _execute(self, request: AnalysisRequestDTO) -> AnalysisReply:
        try:
            result = await analysis_service.run_analysis(request)
            return AnalysisReply(status="succeeded", result=json.loads(result))
        except ControllerShuttingDownError:
            raise
        except FlowerExecutionLostError as exc:
            return failure("flower_execution_lost", exc.message)
        except FlowerCapacityError as exc:
            return failure(exc.message, "Flower execution capacity exceeded.")
        except InsufficientDataError:
            return failure("insufficient_data", "Insufficient data for this analysis.")
        except (
            FlowerUnavailableError,
            BadRequest,
            BadUserInput,
            AnalysisExecutionError,
            DataModelUnavailable,
            DatasetUnavailable,
            FilterError,
            WorkerTaskTimeoutError,
            WorkerUnresponsiveError,
            WorkerMessageTooLargeError,
        ) as exc:
            return failure(type(exc).__name__, getattr(exc, "message", str(exc)))
        except Exception as exc:
            LOGGER.error(
                "Analysis failed request_id=%s (%s)\n%s",
                safe_log_value(request.request_id),
                type(exc).__name__,
                "".join(traceback.format_tb(exc.__traceback__)),
            )
            return failure("internal_error", "Analysis execution failed.")
