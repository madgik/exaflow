"""App served by a real Uvicorn process in ``test_uvicorn_shutdown.py``.

It wires the controller's own shutdown pieces (``run_blocking``, the in-flight
RPC registry and the ``endpoints.shutdown`` lifespan hook) around a gRPC call
that never finishes by itself, and appends what happens to the file named by
``SHUTDOWN_PROBE_EVENTS``, one ``<monotonic seconds> <event>`` line each.
"""

import asyncio
import json
import os
import threading
import time
from concurrent import futures
from contextlib import asynccontextmanager
from types import SimpleNamespace

import grpc
from fastapi import FastAPI
from fastapi.responses import PlainTextResponse

from exaflow.algorithms.specifications import AlgorithmType
from exaflow.controller.http import endpoints
from exaflow.controller.services import set_worker_landscape_aggregator
from exaflow.controller.services.analysis_execution import run_blocking
from exaflow.controller.services.analysis_execution import start_analysis_execution
from exaflow.controller.services.analysis_execution import track_analysis
from exaflow.controller.services.controller_shutdown import register_inflight_rpc
from exaflow.controller.services.rabbitmq.consumer import RabbitMQConsumer
from exaflow.controller.services.rabbitmq.handlers import AnalysisExecutor
from exaflow.controller.services.rabbitmq.handlers import AnalysisReply
from exaflow.controller.services.rabbitmq.settings import RabbitMQSettings
from tests.standalone_tests.controller.analysis_support import ANALYSIS_BODY


def _event(name: str) -> None:
    with open(os.environ["SHUTDOWN_PROBE_EVENTS"], "a") as events:
        events.write(f"{time.monotonic():.3f} {name}\n")


class _Landscape:
    def stop(self, join_timeout=None):
        _event("landscape-stopped")


def _never_finishes(request, context):
    cancelled = threading.Event()
    context.add_callback(cancelled.set)
    cancelled.wait(120)
    return b""


_server = grpc.server(futures.ThreadPoolExecutor(max_workers=8))
_server.add_generic_rpc_handlers(
    (
        grpc.method_handlers_generic_handler(
            "probe.Probe",
            {"Wait": grpc.unary_unary_rpc_method_handler(_never_finishes)},
        ),
    )
)
_port = _server.add_insecure_port("127.0.0.1:0")
_server.start()
_wait = grpc.insecure_channel(f"127.0.0.1:{_port}").unary_unary("/probe.Probe/Wait")


@asynccontextmanager
async def _lifespan(_app: FastAPI):
    set_worker_landscape_aggregator(_Landscape())
    start_analysis_execution()
    settings = RabbitMQSettings(shutdown_drain_timeout=0.1, operation_timeout=1)
    _app.state.rabbitmq = RabbitMQConsumer(
        settings,
        lambda: True,
        queue_name=settings.native_queue,
        limit=1,
        handler=_QueueProbeExecutor(AlgorithmType.EXAREME3, settings.max_result_bytes),
    )
    try:
        yield
    finally:
        await _app.state.rabbitmq.drain()
        _event("queue-drained")
        try:
            await endpoints.shutdown()
        finally:
            await _app.state.rabbitmq.close()


app = FastAPI(lifespan=_lifespan)


def _analysis(name: str) -> str:
    call = _wait.future(b"", timeout=100)
    register_inflight_rpc(call)
    _event(f"{name}:rpc-started")
    try:
        call.result()
    except grpc.FutureCancelledError:
        _event(f"{name}:rpc-cancelled")
        raise
    return "done"


@app.get("/ping", response_class=PlainTextResponse)
async def ping():
    return "pong"


@app.get("/analysis/{name}", response_class=PlainTextResponse)
async def analysis(name: str):
    async with track_analysis():
        try:
            return await run_blocking(_analysis, name)
        finally:
            # The coroutine can take another turn to submit cleanup after
            # the analysis thread exits.
            await asyncio.sleep(0.1)
            await run_blocking(_event, f"{name}:cleanup-ran")


class _QueueProbeExecutor(AnalysisExecutor):
    async def _execute(self, request):
        async with track_analysis():
            try:
                await run_blocking(_analysis, request.request_id)
                return AnalysisReply(status="succeeded", result={})
            finally:
                await run_blocking(_event, f"{request.request_id}:cleanup-ran")


@app.post("/queue/{name}")
async def queue_analysis(name: str):
    async def ack():
        _event(f"{name}:acked")

    async def close():
        _event(f"{name}:channel-closed")

    async def publish(*args, **kwargs):
        _event(f"{name}:reply-published")

    async def declare(*args, **kwargs):
        pass

    channel = SimpleNamespace(
        default_exchange=SimpleNamespace(publish=publish),
        declare_queue=declare,
        close=close,
        is_closed=False,
    )

    async def open_channel(**kwargs):
        return channel

    message = SimpleNamespace(
        body=json.dumps(ANALYSIS_BODY).encode(),
        correlation_id=name,
        reply_to="replies",
        redelivered=False,
        channel=SimpleNamespace(is_closed=False),
        ack=ack,
    )
    connection = SimpleNamespace(is_closed=False, channel=open_channel)
    runtime = app.state.rabbitmq
    runtime.publish_connection = connection
    await runtime._wait_for_delivery_capacity()
    task = asyncio.create_task(runtime.handle(message, connection))
    runtime.deliveries.add(task)
    task.add_done_callback(runtime._delivery_done)
    return {"submitted": name}
