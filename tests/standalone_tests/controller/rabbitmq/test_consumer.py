import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock
from unittest.mock import Mock

import pytest
from aio_pika.exceptions import ChannelNotFoundEntity
from aio_pika.exceptions import ChannelPreconditionFailed
from aio_pika.exceptions import DeliveryError
from aio_pika.exceptions import PublishError
from pamqp.commands import Basic

from exaflow.algorithms.exareme3.utils.error_translation import translate_fedloom_error
from exaflow.algorithms.fedloom.exceptions import FedErrorReason
from exaflow.algorithms.fedloom.exceptions import FedStateError
from exaflow.algorithms.fedloom.exceptions import FedValueError
from exaflow.controller.services.rabbitmq import consumer as module
from exaflow.controller.services.rabbitmq import handlers
from exaflow.controller.services.rabbitmq.settings import RabbitMQSettings
from tests.standalone_tests.controller.analysis_support import ANALYSIS_BODY
from tests.standalone_tests.controller.analysis_support import INVALID_REQUEST_IDS
from tests.standalone_tests.controller.analysis_support import VALID_REQUEST_IDS


def resources(body=None, **metadata):
    events = []
    message = SimpleNamespace(
        body=json.dumps(ANALYSIS_BODY if body is None else body).encode(),
        correlation_id="request-1",
        reply_to="replies",
        redelivered=False,
        channel=SimpleNamespace(is_closed=False, close=AsyncMock()),
        ack=AsyncMock(side_effect=lambda: events.append("ack")),
        reject=AsyncMock(side_effect=lambda **kw: events.append("reject")),
    )
    for key, value in metadata.items():
        setattr(message, key, value)
    reply_channel = SimpleNamespace(
        declare_queue=AsyncMock(),
        default_exchange=SimpleNamespace(
            publish=AsyncMock(side_effect=lambda *a, **kw: events.append("publish"))
        ),
        close=AsyncMock(),
    )
    channel = SimpleNamespace(
        is_closed=False,
        channel=AsyncMock(return_value=reply_channel),
        default_exchange=reply_channel.default_exchange,
        reply_channel=reply_channel,
        close=AsyncMock(),
    )
    return message, channel, events


def consumer(**settings):
    intake = module.AnalysisIntake(RabbitMQSettings(**settings), lambda: True)
    return intake.consumers["exareme3"]


async def deliver(runtime, message, connection):
    """Publish through the same fake when the test does not separate connections."""
    runtime.publish_connection = connection
    await runtime.handle(message, connection)


def test_success_confirms_reply_before_acknowledging(monkeypatch):
    execute = AsyncMock(return_value='{"value": 7}')
    monkeypatch.setattr(handlers.analysis_service, "run_analysis", execute)
    message, channel, events = resources()
    runtime = consumer(publish_timeout=45)
    asyncio.run(deliver(runtime, message, channel))
    assert events == ["publish", "ack"]
    request = execute.call_args.args[0]
    assert request.request_id == "request-1"
    assert execute.call_args.kwargs == {}
    outgoing = channel.default_exchange.publish.call_args.args[0]
    assert json.loads(outgoing.body) == {"status": "succeeded", "result": {"value": 7}}
    assert outgoing.correlation_id == "request-1"
    assert outgoing.delivery_mode == 2
    assert channel.default_exchange.publish.call_args.kwargs["timeout"] == 45
    assert not runtime.handler.executions


def test_translated_statistical_error_replies_with_bad_user_input(monkeypatch):
    error = FedValueError(
        FedErrorReason.INSUFFICIENT_FOLD_SAMPLES, n_samples=7, n_splits=8
    )
    monkeypatch.setattr(
        handlers.analysis_service,
        "run_analysis",
        AsyncMock(side_effect=translate_fedloom_error(error)),
    )
    message, channel, events = resources()

    asyncio.run(deliver(consumer(), message, channel))

    reply = json.loads(channel.default_exchange.publish.call_args.args[0].body)
    assert reply == {
        "status": "failed",
        "error": {
            "code": "BadUserInput",
            "message": (
                "There are too few usable observations for the requested number of "
                "folds. Reduce the number of folds or adjust the filters."
            ),
        },
    }
    assert events == ["publish", "ack"]


def test_convergence_failure_replies_with_analysis_execution_error(monkeypatch):
    error = translate_fedloom_error(
        FedValueError(FedErrorReason.LOGISTIC_CONVERGENCE_FAILED)
    )
    monkeypatch.setattr(
        handlers.analysis_service,
        "run_analysis",
        AsyncMock(side_effect=error),
    )
    message, channel, events = resources()

    asyncio.run(deliver(consumer(), message, channel))

    reply = json.loads(channel.default_exchange.publish.call_args.args[0].body)
    assert reply == {
        "status": "failed",
        "error": {
            "code": "AnalysisExecutionError",
            "message": "Logistic regression could not converge to a stable solution.",
        },
    }
    assert events == ["publish", "ack"]


@pytest.mark.parametrize("body", [{}, {**ANALYSIS_BODY, "request_id": "conflict"}])
def test_invalid_body_replies_without_execution(monkeypatch, body):
    execute = AsyncMock()
    monkeypatch.setattr(handlers.analysis_service, "run_analysis", execute)
    message, channel, events = resources(body)
    asyncio.run(deliver(consumer(), message, channel))
    execute.assert_not_called()
    reply = json.loads(channel.default_exchange.publish.call_args.args[0].body)
    assert reply["error"]["code"] == "invalid_request"
    assert events == ["publish", "ack"]


@pytest.mark.parametrize("request_id", INVALID_REQUEST_IDS[1:])
@pytest.mark.parametrize("body_id", ["omitted", "null", "same"])
def test_invalid_correlation_id_cannot_bypass_dto_validation(
    monkeypatch, request_id, body_id
):
    execute = AsyncMock()
    monkeypatch.setattr(handlers.analysis_service, "run_analysis", execute)
    body = dict(ANALYSIS_BODY)
    if body_id != "omitted":
        body["request_id"] = None if body_id == "null" else request_id
    message, connection, events = resources(body, correlation_id=request_id)
    runtime = consumer()
    asyncio.run(deliver(runtime, message, connection))
    reply = connection.default_exchange.publish.call_args.args[0]
    assert json.loads(reply.body)["error"]["code"] == "invalid_request"
    assert reply.correlation_id == request_id
    execute.assert_not_called()
    assert not runtime.handler.executions
    assert not runtime.handler.completed.entries
    assert events == ["publish", "ack"]


@pytest.mark.parametrize("request_id", INVALID_REQUEST_IDS)
def test_invalid_body_request_id_is_rejected_with_valid_correlation_id(
    monkeypatch, request_id
):
    execute = AsyncMock()
    monkeypatch.setattr(handlers.analysis_service, "run_analysis", execute)
    message, connection, _ = resources({**ANALYSIS_BODY, "request_id": request_id})
    runtime = consumer()
    asyncio.run(deliver(runtime, message, connection))
    reply = connection.default_exchange.publish.call_args.args[0]
    assert json.loads(reply.body)["error"]["code"] == "invalid_request"
    execute.assert_not_called()
    assert not runtime.handler.executions
    assert not runtime.handler.completed.entries


@pytest.mark.parametrize("request_id", VALID_REQUEST_IDS)
@pytest.mark.parametrize("body_id", ["omitted", "null", "same"])
def test_valid_correlation_id_reaches_execution_and_reply_unchanged(
    monkeypatch, request_id, body_id
):
    execute = AsyncMock(return_value="{}")
    monkeypatch.setattr(handlers.analysis_service, "run_analysis", execute)
    body = dict(ANALYSIS_BODY)
    if body_id != "omitted":
        body["request_id"] = None if body_id == "null" else request_id
    message, connection, _ = resources(body, correlation_id=request_id)
    asyncio.run(deliver(consumer(), message, connection))
    assert execute.await_args.args[0].request_id == request_id
    assert (
        connection.default_exchange.publish.call_args.args[0].correlation_id
        == request_id
    )


def test_invalid_correlation_id_is_rejected_before_retained_reply_lookup(monkeypatch):
    execute = AsyncMock()
    monkeypatch.setattr(handlers.analysis_service, "run_analysis", execute)
    message, connection, _ = resources(correlation_id="request\n", redelivered=True)
    runtime = consumer()
    runtime.handler.completed.get = Mock(
        side_effect=AssertionError("Invalid ID reached reply cache")
    )
    asyncio.run(deliver(runtime, message, connection))
    runtime.handler.completed.get.assert_not_called()
    execute.assert_not_called()
    reply = connection.default_exchange.publish.call_args.args[0]
    assert json.loads(reply.body)["error"]["code"] == "invalid_request"


@pytest.mark.parametrize("field", ["correlation_id", "reply_to"])
@pytest.mark.parametrize("value", [None, ""])
def test_missing_routing_metadata_dead_letters(field, value):
    message, channel, events = resources(**{field: value})
    asyncio.run(deliver(consumer(), message, channel))
    assert events == ["reject"]
    message.reject.assert_awaited_once_with(requeue=False)
    channel.default_exchange.publish.assert_not_called()


def test_transient_publish_failure_retries_reply_without_reexecution(monkeypatch):
    monkeypatch.setattr(
        handlers.analysis_service, "run_analysis", AsyncMock(return_value="{}")
    )
    message, channel, _ = resources()
    channel.default_exchange.publish.side_effect = [TimeoutError(), None]
    runtime = consumer()
    runtime._retry = AsyncMock()
    asyncio.run(deliver(runtime, message, channel))
    message.ack.assert_awaited_once()
    message.reject.assert_not_called()
    message.channel.close.assert_not_called()
    channel.close.assert_not_called()
    assert channel.default_exchange.publish.await_count == 2
    handlers.analysis_service.run_analysis.assert_awaited_once()


def test_unroutable_reply_dead_letters_request(monkeypatch):
    monkeypatch.setattr(
        handlers.analysis_service, "run_analysis", AsyncMock(return_value="{}")
    )
    message, channel, _ = resources()
    channel.default_exchange.publish.side_effect = PublishError(
        SimpleNamespace(
            delivery=Basic.Return(
                reply_code=312, reply_text="NO_ROUTE", routing_key="replies"
            )
        ),
        Basic.Return(),
    )
    asyncio.run(deliver(consumer(), message, channel))
    message.reject.assert_awaited_once_with(requeue=False)
    message.ack.assert_not_called()


def test_missing_destination_is_rejected_before_execution(monkeypatch):
    execute = AsyncMock()
    monkeypatch.setattr(handlers.analysis_service, "run_analysis", execute)
    message, connection, _ = resources()
    connection.reply_channel.declare_queue.side_effect = ChannelNotFoundEntity(
        404, "NOT_FOUND"
    )
    asyncio.run(deliver(consumer(), message, connection))
    execute.assert_not_called()
    connection.reply_channel.declare_queue.assert_awaited_once_with(
        "replies", passive=True, timeout=5
    )
    message.reject.assert_awaited_once_with(requeue=False)
    message.channel.close.assert_not_called()


def test_broker_nack_does_not_interrupt_another_delivery(monkeypatch):
    async def scenario():
        running, release = asyncio.Event(), asyncio.Event()

        async def execute(request, **kwargs):
            if request.request_id == "other-request":
                running.set()
                await release.wait()
            return "{}"

        mock = AsyncMock(side_effect=execute)
        monkeypatch.setattr(handlers.analysis_service, "run_analysis", mock)
        runtime = consumer()
        bad, connection, _ = resources()
        good, other, _ = resources(correlation_id="other-request")
        # Both source deliveries share the same consuming channel/connection.
        good.channel = bad.channel
        connection.channel.side_effect = [other.reply_channel, connection.reply_channel]
        connection.default_exchange.publish.side_effect = DeliveryError(
            None, Basic.Nack(delivery_tag=1)
        )
        first = asyncio.create_task(deliver(runtime, good, connection))
        await running.wait()
        await deliver(runtime, bad, connection)
        bad.reject.assert_awaited_once_with(requeue=False)
        assert not first.done()
        bad.channel.close.assert_not_called()
        connection.close.assert_not_called()
        release.set()
        await first
        good.ack.assert_awaited_once()
        assert sorted(call.args[0].request_id for call in mock.await_args_list) == [
            "other-request",
            "request-1",
        ]

    asyncio.run(scenario())


@pytest.mark.parametrize("failure_stage", ["publish", "ack"])
def test_redelivery_reuses_completed_result_after_handler_exits(
    monkeypatch, failure_stage
):
    async def scenario():
        execute = AsyncMock(return_value='{"value": 42}')
        monkeypatch.setattr(handlers.analysis_service, "run_analysis", execute)
        runtime = consumer()
        first, connection, _ = resources()

        async def disconnected(*args, **kwargs):
            connection.is_closed = True
            raise ConnectionError("disconnected")

        if failure_stage == "publish":
            connection.default_exchange.publish.side_effect = disconnected
        else:
            first.ack.side_effect = disconnected
        await deliver(runtime, first, connection)
        assert not runtime.handler.executions
        assert runtime.handler.completed.get("request-1") is not None
        second, replacement, _ = resources(redelivered=True)
        await deliver(runtime, second, replacement)
        execute.assert_awaited_once()
        assert json.loads(replacement.default_exchange.publish.call_args.args[0].body)[
            "result"
        ] == {"value": 42}
        second.ack.assert_awaited_once()
        assert runtime.handler.completed.get("request-1") is None

    asyncio.run(scenario())


def test_settled_request_id_can_start_a_fresh_execution(monkeypatch):
    async def scenario():
        execute = AsyncMock(return_value="{}")
        monkeypatch.setattr(handlers.analysis_service, "run_analysis", execute)
        runtime = consumer()
        for _ in range(2):
            message, connection, _ = resources()
            await deliver(runtime, message, connection)
        assert execute.await_count == 2

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "bound", ["REPLY_CACHE_TTL", "REPLY_CACHE_ENTRIES", "REPLY_CACHE_BYTES"]
)
def test_expired_or_evicted_reply_allows_recomputation(monkeypatch, bound):
    async def scenario():
        monkeypatch.setattr(handlers, bound, 0)
        execute = AsyncMock(return_value="{}")
        monkeypatch.setattr(handlers.analysis_service, "run_analysis", execute)
        runtime = consumer()
        first, connection, _ = resources()

        async def disconnected(*args, **kwargs):
            connection.is_closed = True
            raise ConnectionError()

        connection.default_exchange.publish.side_effect = disconnected
        await deliver(runtime, first, connection)
        second, replacement, _ = resources(redelivered=True)
        await deliver(runtime, second, replacement)
        assert execute.await_count == 2
        second.ack.assert_awaited_once()

    asyncio.run(scenario())


def test_cancelled_handler_retains_its_finishing_execution_for_redelivery(monkeypatch):
    async def scenario():
        entered, release = asyncio.Event(), asyncio.Event()

        async def execute(*args, **kwargs):
            entered.set()
            await release.wait()
            return "{}"

        mock = AsyncMock(side_effect=execute)
        monkeypatch.setattr(handlers.analysis_service, "run_analysis", mock)
        runtime = consumer()
        first, connection, _ = resources()
        handler = asyncio.create_task(deliver(runtime, first, connection))
        await asyncio.wait_for(entered.wait(), 1)
        execution = runtime.handler.executions["request-1"]
        handler.cancel()
        with pytest.raises(asyncio.CancelledError):
            await handler
        assert not execution.cancelled()
        release.set()
        await execution
        assert not runtime.handler.executions
        second, replacement, _ = resources(redelivered=True)
        await deliver(runtime, second, replacement)
        mock.assert_awaited_once()
        second.ack.assert_awaited_once()

    asyncio.run(scenario())


def test_reply_cache_expires_and_evicts_by_bytes_and_count(monkeypatch):
    now = [0]
    monkeypatch.setattr(handlers.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(handlers, "REPLY_CACHE_ENTRIES", 2)
    monkeypatch.setattr(handlers, "REPLY_CACHE_BYTES", 5)
    cache = handlers.ReplyCache()
    cache.put("first", b"12")
    cache.put("second", b"34")
    cache.put("third", b"56")
    assert cache.get("first") is None
    assert cache.get("second") == b"34"
    cache.put("fourth", b"7890")
    assert cache.size == 4
    assert cache.get("second") is None
    cache.put("oversize", b"123456")
    assert cache.get("oversize") is None
    now[0] = handlers.REPLY_CACHE_TTL
    assert cache.get("fourth") is None
    assert cache.size == 0


def test_diagnostics_include_channel_reason_but_never_bodies_or_urls():
    reason = module.error_summary(
        ExceptionGroup(
            "connection",
            [
                ChannelPreconditionFailed(
                    406,
                    "PRECONDITION_FAILED inequivalent arg x-max-length\namqp://user:secret@host",
                )
            ],
        )
    )
    assert "406" in reason and "inequivalent arg" in reason
    assert "secret" not in reason and "\n" not in reason
    assert "secret" not in module.error_summary(
        ConnectionError("amqp://user:secret@host")
    )
    assert "secret" not in module.error_summary(
        DeliveryError(SimpleNamespace(body=b"secret"), Basic.Nack())
    )


def test_active_redelivery_shares_execution(monkeypatch):
    async def scenario():
        entered, release = asyncio.Event(), asyncio.Event()

        async def execute(*args, **kw):
            entered.set()
            await release.wait()
            return "{}"

        mock = AsyncMock(side_effect=execute)
        monkeypatch.setattr(handlers.analysis_service, "run_analysis", mock)
        runtime = consumer()
        first, ch1, _ = resources()
        second, ch2, _ = resources()
        task1 = asyncio.create_task(deliver(runtime, first, ch1))
        await entered.wait()
        task2 = asyncio.create_task(deliver(runtime, second, ch2))
        await asyncio.sleep(0)
        release.set()
        await asyncio.gather(task1, task2)
        assert mock.await_count == 1
        first.ack.assert_awaited_once()
        second.ack.assert_awaited_once()

    asyncio.run(scenario())


def test_request_and_result_size_limits(monkeypatch):
    message, channel, _ = resources()
    monkeypatch.setattr(module, "MAX_REQUEST_BYTES", 1)
    asyncio.run(deliver(consumer(), message, channel))
    assert (
        json.loads(channel.default_exchange.publish.call_args.args[0].body)["error"][
            "code"
        ]
        == "request_too_large"
    )
    monkeypatch.setattr(module, "MAX_REQUEST_BYTES", 16 * 1024 * 1024)
    monkeypatch.setattr(
        handlers.analysis_service,
        "run_analysis",
        AsyncMock(return_value=json.dumps({"x": "x" * 2000})),
    )
    message, channel, _ = resources()
    asyncio.run(deliver(consumer(max_result_bytes=1024), message, channel))
    assert (
        json.loads(channel.default_exchange.publish.call_args.args[0].body)["error"][
            "code"
        ]
        == "result_too_large"
    )


@pytest.mark.parametrize(
    "error",
    [
        RuntimeError("secret payload"),
        translate_fedloom_error(FedStateError(FedErrorReason.MODEL_NOT_FITTED)),
    ],
)
def test_unexpected_errors_do_not_expose_exception_details(monkeypatch, error):
    monkeypatch.setattr(
        handlers.analysis_service,
        "run_analysis",
        AsyncMock(side_effect=error),
    )
    message, channel, _ = resources()
    asyncio.run(deliver(consumer(), message, channel))
    body = channel.default_exchange.publish.call_args.args[0].body
    assert b"internal_error" in body and str(error).encode() not in body


def test_shutdown_error_is_redelivered_not_terminal(monkeypatch):
    monkeypatch.setattr(
        handlers.analysis_service,
        "run_analysis",
        AsyncMock(side_effect=module.ControllerShuttingDownError()),
    )
    message, channel, _ = resources()
    asyncio.run(deliver(consumer(), message, channel))
    message.ack.assert_not_called()
    channel.default_exchange.publish.assert_not_called()


def test_drain_stops_deliveries_before_waiting_for_work():
    async def scenario():
        runtime = consumer(shutdown_drain_timeout=0)
        runtime.iterator = SimpleNamespace(close=AsyncMock())
        job = asyncio.create_task(asyncio.Event().wait())
        runtime.deliveries.add(job)
        await runtime.drain()
        runtime.iterator.close.assert_awaited_once()
        assert not job.cancelled()
        await runtime.close()
        assert job.cancelled()

    asyncio.run(scenario())


def test_drain_interrupts_reply_retry_without_acknowledging(monkeypatch):
    async def scenario():
        monkeypatch.setattr(
            handlers.analysis_service, "run_analysis", AsyncMock(return_value="{}")
        )
        message, connection, _ = resources()
        connection.default_exchange.publish.side_effect = TimeoutError()
        runtime = consumer(shutdown_drain_timeout=1)
        retrying = asyncio.Event()
        original_retry = runtime._retry

        async def retry(delay):
            retrying.set()
            await original_retry(delay)

        runtime._retry = retry
        delivery = asyncio.create_task(deliver(runtime, message, connection))
        runtime.deliveries.add(delivery)
        await asyncio.wait_for(retrying.wait(), 1)
        await asyncio.wait_for(runtime.drain(), 1)
        await delivery
        message.ack.assert_not_called()
        message.reject.assert_not_called()
        message.channel.close.assert_not_called()
        await runtime.close()

    asyncio.run(scenario())


def test_close_cleans_up_reply_channels_concurrently(monkeypatch):
    async def scenario():
        runtime = consumer(operation_timeout=1)
        entered, closing, release = asyncio.Event(), asyncio.Event(), asyncio.Event()
        started_count, closing_count = 0, 0

        async def execute(*args, **kwargs):
            nonlocal started_count
            started_count += 1
            if started_count == 3:
                entered.set()
            await asyncio.Event().wait()

        async def close():
            nonlocal closing_count
            closing_count += 1
            if closing_count == 3:
                closing.set()
            await release.wait()

        monkeypatch.setattr(handlers.analysis_service, "run_analysis", execute)
        for index in range(3):
            message, connection, _ = resources(correlation_id=f"job-{index}")
            connection.reply_channel.close.side_effect = close
            runtime.deliveries.add(
                asyncio.create_task(deliver(runtime, message, connection))
            )
        await asyncio.wait_for(entered.wait(), 1)
        shutdown = asyncio.create_task(runtime.close())
        try:
            await asyncio.wait_for(closing.wait(), 1)
        finally:
            release.set()
        await asyncio.wait_for(shutdown, 1)
        assert all(task.done() for task in runtime.deliveries)

    asyncio.run(scenario())


def test_broker_outage_retries_and_stays_independent_of_http(monkeypatch):
    async def scenario():
        disconnected = asyncio.Event()

        async def connect(*args, **kwargs):
            disconnected.set()
            raise ConnectionError("amqp://private-credentials")

        monkeypatch.setattr(module.aio_pika, "connect", connect)
        runtime = consumer(enabled=True, url="amqp://localhost")
        runtime.start()
        await disconnected.wait()
        await asyncio.sleep(0)
        assert runtime.health()["last_error"] == "ConnectionError"
        assert not runtime.health()["consuming"]
        await runtime.drain()
        await runtime.close()

    asyncio.run(scenario())


def test_configuration_validation_redacts_credentials():
    from pydantic import ValidationError

    with pytest.raises(ValidationError) as exc:
        RabbitMQSettings(enabled=True, url="bad://secret-password")
    assert "secret-password" not in str(exc.value)


def test_supervisor_bounds_delivery_handlers_and_drains_without_closing_active_replies(
    monkeypatch,
):
    async def scenario():
        monkeypatch.setattr(module, "max_concurrent_experiments", lambda: 2)
        messages = [resources()[0] for _ in range(3)]
        for index, message in enumerate(messages):
            message.correlation_id = f"job-{index}"
        released = asyncio.Event()
        started = asyncio.Event()
        completed = asyncio.Event()
        calls = 0

        async def execute(*args, **kwargs):
            nonlocal calls
            calls += 1
            if calls == 2:
                started.set()
            await released.wait()
            if calls == 3:
                completed.set()
            return "{}"

        monkeypatch.setattr(
            handlers.analysis_service, "run_analysis", AsyncMock(side_effect=execute)
        )

        class Iterator:
            def __init__(self):
                self.items = iter(messages)
                self.closed = asyncio.Event()

            async def __aenter__(self):
                return self

            async def __aexit__(self, *args):
                await self.close()

            def __aiter__(self):
                return self

            async def __anext__(self):
                if self.closed.is_set():
                    raise StopAsyncIteration
                item = next(self.items, None)
                if item is not None:
                    return item
                await self.closed.wait()
                raise StopAsyncIteration

            async def close(self):
                self.closed.set()

        iterator = Iterator()
        queue = SimpleNamespace(
            iterator=lambda: iterator,
            declare=AsyncMock(return_value=SimpleNamespace(consumer_count=1)),
        )
        channel = SimpleNamespace(
            set_qos=AsyncMock(),
            declare_queue=AsyncMock(return_value=queue),
            default_exchange=SimpleNamespace(publish=AsyncMock()),
            close=AsyncMock(),
        )

        class Connection:
            is_closed = False

            def __init__(self):
                self.opened = 0

            async def __aenter__(self):
                return self

            async def __aexit__(self, *args):
                await self.close()

            async def channel(self, **kwargs):
                self.opened += 1
                return channel if self.opened == 1 else resources()[1].reply_channel

            async def close(self):
                self.is_closed = True

        connection = Connection()
        monkeypatch.setattr(
            module.aio_pika, "connect", AsyncMock(return_value=connection)
        )
        runtime = consumer(enabled=True, url="amqp://localhost")
        runtime.start()
        await asyncio.wait_for(started.wait(), 2)
        channel.set_qos.assert_awaited_once_with(prefetch_count=2)
        assert runtime.health()["active_jobs"] == 2
        assert len(runtime.deliveries) == 2
        released.set()
        await asyncio.wait_for(completed.wait(), 2)
        await runtime.drain()
        assert not connection.is_closed
        for message in messages:
            message.ack.assert_awaited_once()
        await runtime.close()
        assert connection.is_closed

    asyncio.run(scenario())


def test_cancelled_subscription_interrupts_waiting_iterator(monkeypatch):
    async def scenario():
        runtime = consumer(enabled=True, url="amqp://localhost")
        runtime.consuming = True
        queue = SimpleNamespace(
            declare=AsyncMock(return_value=SimpleNamespace(consumer_count=0))
        )
        interrupted = asyncio.Event()

        async def wait_for_message():
            try:
                await asyncio.Event().wait()
            finally:
                interrupted.set()

        with pytest.raises(ExceptionGroup) as exc:
            async with asyncio.TaskGroup() as tasks:
                tasks.create_task(wait_for_message())
                tasks.create_task(runtime._monitor_subscription(queue))
        assert isinstance(exc.value.exceptions[0], ConnectionError)
        assert interrupted.is_set()
        assert not runtime.health()["consuming"]

    asyncio.run(scenario())


def test_supervisor_reconnects_after_subscription_disappears(monkeypatch):
    async def scenario():
        restored = asyncio.Event()
        connections = []

        class Iterator:
            def __init__(self, second):
                self.closed = asyncio.Event()
                self.second = second

            async def __aenter__(self):
                if self.second:
                    restored.set()
                return self

            async def __aexit__(self, *args):
                await self.close()

            def __aiter__(self):
                return self

            async def __anext__(self):
                await self.closed.wait()
                raise StopAsyncIteration

            async def close(self):
                self.closed.set()

        class Connection:
            is_closed = False

            def __init__(self, second):
                iterator = Iterator(second)
                queue = SimpleNamespace(
                    iterator=lambda: iterator,
                    declare=AsyncMock(
                        return_value=SimpleNamespace(consumer_count=int(second))
                    ),
                )
                self.amqp_channel = SimpleNamespace(
                    set_qos=AsyncMock(), declare_queue=AsyncMock(return_value=queue)
                )

            async def __aenter__(self):
                return self

            async def __aexit__(self, *args):
                self.is_closed = True

            async def channel(self, **kwargs):
                return self.amqp_channel

            async def close(self):
                self.is_closed = True

        publishers = []

        class Publisher:
            def __init__(self):
                self.is_closed = False

            async def channel(self, **kwargs):
                raise AssertionError("supervisor opened a reply channel")

            async def close(self):
                self.is_closed = True

        async def connect(*args, **kwargs):
            name = kwargs["client_properties"]["connection_name"]
            if name == "exaflow-analysis-publisher":
                publisher = Publisher()
                publishers.append(publisher)
                return publisher
            connection = Connection(len(connections) == 1)
            connections.append(connection)
            return connection

        monkeypatch.setattr(module.aio_pika, "connect", connect)
        runtime = consumer(enabled=True, url="amqp://localhost")
        runtime.start()
        try:
            await asyncio.wait_for(restored.wait(), 4)
            assert len(connections) == 2
            assert connections[0].is_closed
            assert not connections[1].is_closed
            assert len(publishers) == 1
            assert runtime.publish_connection is publishers[0]
            assert not publishers[0].is_closed
            assert runtime.health()["consuming"]
            assert runtime.health()["connected"]
        finally:
            await runtime.drain()
            await runtime.close()
        assert connections[1].is_closed
        assert publishers[0].is_closed

    asyncio.run(scenario())


def test_reply_channels_use_the_publisher_connection(monkeypatch):
    async def scenario():
        monkeypatch.setattr(
            handlers.analysis_service, "run_analysis", AsyncMock(return_value="{}")
        )
        message, publisher, events = resources()
        consuming = SimpleNamespace(
            is_closed=False,
            channel=AsyncMock(
                side_effect=AssertionError("reply channel opened on the consumer")
            ),
            close=AsyncMock(),
        )
        runtime = consumer()
        runtime.connection = consuming
        runtime.publish_connection = publisher
        await runtime.handle(message, consuming)
        publisher.channel.assert_awaited()
        consuming.channel.assert_not_called()
        consuming.close.assert_not_called()
        message.channel.close.assert_not_called()
        assert events == ["publish", "ack"]

    asyncio.run(scenario())


def test_publisher_drop_reconnects_without_stopping_consumption(monkeypatch, caplog):
    async def scenario():
        monkeypatch.setattr(
            handlers.analysis_service,
            "run_analysis",
            AsyncMock(return_value='{"value": 1}'),
        )
        message, failed, _events = resources()
        consuming = SimpleNamespace(
            is_closed=False,
            channel=AsyncMock(
                side_effect=AssertionError("reply channel opened on the consumer")
            ),
            close=AsyncMock(),
        )
        replacement_reply = SimpleNamespace(
            declare_queue=AsyncMock(),
            default_exchange=SimpleNamespace(publish=AsyncMock()),
            close=AsyncMock(),
        )
        replacement = SimpleNamespace(
            is_closed=False,
            channel=AsyncMock(return_value=replacement_reply),
            close=AsyncMock(),
        )

        async def connect(url, **kwargs):
            assert kwargs["client_properties"] == {
                "connection_name": "exaflow-analysis-publisher"
            }
            assert url == "amqp://user:secret@broker"
            return replacement

        monkeypatch.setattr(module.aio_pika, "connect", connect)

        async def fail_publish(*args, **kwargs):
            failed.is_closed = True
            raise ConnectionError("amqp://user:secret@broker")

        failed.default_exchange.publish.side_effect = fail_publish
        runtime = consumer(url="amqp://user:secret@broker")
        runtime.connection = consuming
        runtime.publish_connection = failed
        cached = asyncio.Event()

        async def retry(delay):
            assert runtime.handler.completed.get("request-1") is not None
            assert runtime.connection is consuming
            assert not consuming.is_closed
            consuming.close.assert_not_called()
            cached.set()

        runtime._retry = retry
        with caplog.at_level("WARNING"):
            await runtime.handle(message, consuming)
        assert cached.is_set()
        assert runtime.publish_connection is replacement
        assert runtime.connection is consuming
        replacement.channel.assert_awaited()
        failed.channel.assert_awaited()
        consuming.channel.assert_not_called()
        consuming.close.assert_not_called()
        message.channel.close.assert_not_called()
        message.ack.assert_awaited_once()
        handlers.analysis_service.run_analysis.assert_awaited_once()
        assert runtime.handler.completed.get("request-1") is None
        assert runtime.health()["connected"] is True
        assert runtime.health()["last_error"] == "ConnectionError"
        assert "secret" not in caplog.text
        assert "amqp://" not in caplog.text

    asyncio.run(scenario())


def test_publisher_connect_failure_redacts_the_url(monkeypatch, caplog):
    async def scenario():
        failed = asyncio.Event()
        consumer_connection = None

        class ConsumerConnection:
            def __init__(self):
                self.is_closed = False

            async def __aenter__(self):
                return self

            async def __aexit__(self, *args):
                self.is_closed = True

            async def channel(self, **kwargs):
                raise AssertionError("consumer channel opened without a publisher")

            async def close(self):
                self.is_closed = True

        async def connect(url, **kwargs):
            nonlocal consumer_connection
            name = kwargs["client_properties"]["connection_name"]
            if name == "exaflow-analysis-publisher":
                failed.set()
                raise ConnectionError(f"refused {url}")
            consumer_connection = ConsumerConnection()
            return consumer_connection

        monkeypatch.setattr(module.aio_pika, "connect", connect)
        runtime = consumer(enabled=True, url="amqp://user:secret@broker")
        with caplog.at_level("WARNING"):
            runtime.start()
            await asyncio.wait_for(failed.wait(), 1)
            await asyncio.sleep(0)
            assert runtime.health()["last_error"] == "ConnectionError"
            assert runtime.health()["connected"] is False
            assert not runtime.health()["consuming"]
            assert consumer_connection.is_closed
            assert "secret" not in caplog.text
            assert "amqp://" not in caplog.text
            await runtime.drain()
            await runtime.close()

    asyncio.run(scenario())


def test_close_closes_both_connections_within_one_operation_timeout():
    async def scenario():
        runtime = consumer(operation_timeout=1)
        current = 0
        peak = 0

        async def close():
            nonlocal current, peak
            current += 1
            peak = max(peak, current)
            await asyncio.sleep(0.4)
            current -= 1

        runtime.connection = SimpleNamespace(is_closed=False, close=close)
        runtime.publish_connection = SimpleNamespace(is_closed=False, close=close)
        started = asyncio.get_running_loop().time()
        await runtime.close()
        elapsed = asyncio.get_running_loop().time() - started
        assert peak == 2
        assert elapsed < 0.75

    asyncio.run(scenario())


def test_retiring_stale_publisher_does_not_close_replacement():
    async def scenario():
        stale = SimpleNamespace(is_closed=True, close=AsyncMock())
        replacement = SimpleNamespace(is_closed=False, close=AsyncMock())
        runtime = consumer()
        runtime.publish_connection = replacement
        await runtime._retire_publish_connection(stale)
        assert runtime.publish_connection is replacement
        replacement.close.assert_not_awaited()
        stale.close.assert_not_awaited()

    asyncio.run(scenario())


def test_monitor_restores_dropped_publisher_while_idle(monkeypatch):
    async def scenario():
        restored = asyncio.Event()
        dropped = SimpleNamespace(is_closed=True, close=AsyncMock())
        replacement = SimpleNamespace(is_closed=False, close=AsyncMock())
        queue = SimpleNamespace(
            declare=AsyncMock(return_value=SimpleNamespace(consumer_count=1))
        )

        async def connect(url, **kwargs):
            assert kwargs["client_properties"] == {
                "connection_name": "exaflow-analysis-publisher"
            }
            restored.set()
            return replacement

        monkeypatch.setattr(module.aio_pika, "connect", connect)
        runtime = consumer(enabled=True, url="amqp://localhost")
        runtime.connection = SimpleNamespace(is_closed=False)
        runtime.publish_connection = dropped
        runtime.consuming = True
        assert runtime.health()["connected"] is False

        monitor = asyncio.create_task(runtime._monitor_subscription(queue))
        try:
            await asyncio.wait_for(restored.wait(), 3)
            await asyncio.sleep(0)
            assert runtime.publish_connection is replacement
            assert runtime.health()["connected"] is True
        finally:
            runtime.stopping = True
            monitor.cancel()
            await asyncio.gather(monitor, return_exceptions=True)

    asyncio.run(scenario())


async def _connected_aio_pika_connection(monkeypatch, *, drop_on_channel=False):
    """Build a real aio_pika.Connection backed by a minimal aiormq underlay."""
    from aio_pika.connection import Connection as AioPikaConnection
    from aio_pika.connection import UnderlayConnection

    loop = asyncio.get_running_loop()

    class FakeUnderlay:
        def __init__(self):
            self.closing = loop.create_future()
            self.connected = asyncio.Event()
            self.connected.set()

        @property
        def is_closed(self):
            return self.closing.done()

        async def ready(self):
            await self.connected.wait()

        async def channel(self, **kwargs):
            if drop_on_channel and not self.closing.done():
                self.closing.set_exception(ConnectionResetError("transport dropped"))
            if self.is_closed:
                raise RuntimeError("Connection closed")
            raise AssertionError("unexpected open channel call")

        async def close(self, exc=None):
            if not self.closing.done():
                self.closing.set_result(None)

    underlay = FakeUnderlay()
    monkeypatch.setattr(
        UnderlayConnection,
        "make_connection",
        classmethod(AsyncMock(return_value=underlay)),
    )
    conn = AioPikaConnection("amqp://guest:guest@localhost/", loop=loop)
    await conn.connect()
    return conn, underlay


def test_transport_drop_on_aio_pika_connection_restores_idle_publisher(monkeypatch):
    async def scenario():
        dropped, underlay = await _connected_aio_pika_connection(monkeypatch)
        restored = asyncio.Event()
        replacement = SimpleNamespace(is_closed=False, close=AsyncMock())
        queue = SimpleNamespace(
            declare=AsyncMock(return_value=SimpleNamespace(consumer_count=1))
        )

        async def connect(url, **kwargs):
            assert kwargs["client_properties"] == {
                "connection_name": "exaflow-analysis-publisher"
            }
            restored.set()
            return replacement

        monkeypatch.setattr(module.aio_pika, "connect", connect)
        runtime = consumer(enabled=True, url="amqp://localhost")
        runtime.connection = SimpleNamespace(is_closed=False)
        runtime.publish_connection = dropped
        runtime.consuming = True
        assert runtime.health()["connected"] is True

        # Simulate unexpected transport closure in aio-pika 9.6.2:
        # underlay closes and clears connected, while Connection.is_closed stays False.
        underlay.closing.set_exception(ConnectionResetError("transport dropped"))
        assert runtime.health()["connected"] is False
        await asyncio.wait_for(dropped.transport.close_callback.wait(), 1)
        assert dropped.is_closed is False
        assert not dropped.connected.is_set()
        assert runtime.health()["connected"] is False

        monitor = asyncio.create_task(runtime._monitor_subscription(queue))
        try:
            await asyncio.wait_for(restored.wait(), 3)
            await asyncio.sleep(0)
            assert runtime.publish_connection is replacement
            assert dropped.is_closed is True
            assert runtime.health()["connected"] is True
        finally:
            runtime.stopping = True
            monitor.cancel()
            await asyncio.gather(monitor, return_exceptions=True)

    asyncio.run(scenario())


def test_delivery_recovers_after_aio_pika_transport_drop_raises_runtime_error(
    monkeypatch,
):
    async def scenario():
        monkeypatch.setattr(
            handlers.analysis_service,
            "run_analysis",
            AsyncMock(return_value='{"value": 9}'),
        )
        dropped, _underlay = await _connected_aio_pika_connection(
            monkeypatch, drop_on_channel=True
        )
        message, replacement, events = resources()
        consuming = SimpleNamespace(
            is_closed=False,
            channel=AsyncMock(
                side_effect=AssertionError("reply channel opened on the consumer")
            ),
            close=AsyncMock(),
        )
        monkeypatch.setattr(
            module.aio_pika, "connect", AsyncMock(return_value=replacement)
        )
        runtime = consumer(url="amqp://localhost")
        runtime.connection = consuming
        runtime.publish_connection = dropped
        runtime._retry = AsyncMock()

        # The transport drops inside channel creation, leaving Connection.is_closed False
        # while aiormq raises RuntimeError. handle() must retire dropped and recover.
        await runtime.handle(message, consuming)
        assert dropped.is_closed is True
        assert runtime.publish_connection is replacement
        assert runtime.health()["last_error"] == "RuntimeError"
        assert events == ["publish", "ack"]
        assert runtime.health()["connected"] is True

    asyncio.run(scenario())


def test_channel_open_failure_does_not_retire_replacement_publisher(monkeypatch):
    async def scenario():
        monkeypatch.setattr(
            handlers.analysis_service,
            "run_analysis",
            AsyncMock(return_value='{"value": 2}'),
        )
        message, replacement, events = resources()
        consuming = SimpleNamespace(
            is_closed=False,
            channel=AsyncMock(
                side_effect=AssertionError("reply channel opened on the consumer")
            ),
            close=AsyncMock(),
        )
        channel_opening = asyncio.Event()
        fail_channel = asyncio.Event()

        async def slow_failing_channel(**kwargs):
            channel_opening.set()
            await fail_channel.wait()
            raise ConnectionError("stale publisher dropped during channel open")

        stale = SimpleNamespace(
            is_closed=False,
            channel=AsyncMock(side_effect=slow_failing_channel),
            close=AsyncMock(),
        )
        runtime = consumer(url="amqp://localhost")
        runtime.connection = consuming
        runtime.publish_connection = stale
        runtime._retry = AsyncMock()

        delivery = asyncio.create_task(runtime.handle(message, consuming))
        await asyncio.wait_for(channel_opening.wait(), 1)

        # Another delivery replaces the stale publisher while delivery is mid-channel-open.
        runtime.publish_connection = replacement
        fail_channel.set()

        await asyncio.wait_for(delivery, 1)
        assert runtime.publish_connection is replacement
        replacement.close.assert_not_awaited()
        assert events == ["publish", "ack"]

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "algorithm_type, expected_queue",
    [
        (module.AlgorithmType.EXAREME3, "exaflow.analysis.exareme3"),
        (module.AlgorithmType.FLOWER, "exaflow.analysis.flower"),
    ],
)
def test_router_forwards_original_body_before_ack(
    monkeypatch, algorithm_type, expected_queue
):
    router = module.AnalysisIntake(RabbitMQSettings(), lambda: True).consumers["router"]
    message, channel, events = resources(message_id="original")
    monkeypatch.setitem(
        handlers.specifications.enabled_algorithms,
        "sample_algo",
        SimpleNamespace(type=algorithm_type),
    )
    asyncio.run(deliver(router, message, channel))
    assert events == ["publish", "ack"]
    call = channel.default_exchange.publish.call_args
    assert call.kwargs["routing_key"] == expected_queue
    assert call.kwargs["mandatory"]
    forwarded = call.args[0]
    assert forwarded.body == message.body
    assert forwarded.reply_to == message.reply_to
    assert forwarded.correlation_id == message.correlation_id
    assert forwarded.message_id == message.message_id
    assert forwarded.delivery_mode == 2


@pytest.mark.parametrize("error", [TimeoutError(), DeliveryError(None, Basic.Nack())])
def test_router_retries_only_the_failure_reply(monkeypatch, error):
    router = module.AnalysisIntake(RabbitMQSettings(), lambda: True).consumers["router"]
    monkeypatch.setattr(router, "_retry", AsyncMock())
    message, channel, events = resources()
    monkeypatch.setattr(
        handlers.specifications,
        "get_algorithm_type",
        lambda name: module.AlgorithmType.EXAREME3,
    )
    publish = channel.default_exchange.publish
    publish.side_effect = [error, TimeoutError(), None]
    asyncio.run(deliver(router, message, channel))
    assert [call.kwargs["routing_key"] for call in publish.call_args_list] == [
        "exaflow.analysis.exareme3",
        "replies",
        "replies",
    ]
    reply = json.loads(publish.call_args.args[0].body)
    assert reply["error"]["code"] == "analysis_forwarding_failed"
    assert events == ["ack"]


@pytest.mark.parametrize(
    "payload,code",
    [
        ({**ANALYSIS_BODY, "algorithm": {"name": "does_not_exist"}}, "BadRequest"),
        ({"algorithm": {"name": "pca"}}, "invalid_request"),
        ({**ANALYSIS_BODY, "algorithm": {}}, "invalid_request"),
        ({**ANALYSIS_BODY, "algorithm": {"name": 123}}, "invalid_request"),
        ({**ANALYSIS_BODY, "unexpected": True}, "invalid_request"),
        ({**ANALYSIS_BODY, "request_id": "other"}, "invalid_request"),
    ],
)
def test_router_terminal_errors(payload, code):
    router = module.AnalysisIntake(RabbitMQSettings(), lambda: True).consumers["router"]
    message, channel, events = resources(payload)
    asyncio.run(deliver(router, message, channel))
    assert events == ["publish", "ack"]
    call = channel.default_exchange.publish.call_args
    assert call.kwargs["routing_key"] == message.reply_to
    assert json.loads(call.args[0].body)["error"]["code"] == code


def test_topology_declares_all_queues_and_reserves_flower():
    runtime = module.AnalysisIntake(
        RabbitMQSettings(request_queue="jobs"), lambda: True
    )
    assert set(runtime.consumers) == {"router", "exareme3"}
    for name, consumer in runtime.consumers.items():
        channel = SimpleNamespace(
            declare_queue=AsyncMock(side_effect=lambda q, **kw: q)
        )
        queue = asyncio.run(consumer._declare_queues(channel))
        assert queue == ("jobs" if name == "router" else "jobs.exareme3")
        calls = channel.declare_queue.call_args_list
        assert [call.args[0] for call in calls] == [
            "exaflow.analysis.dead",
            "jobs",
            "jobs.exareme3",
            "jobs.flower",
        ]
        for call in calls[1:]:
            assert call.kwargs["durable"]
            arguments = call.kwargs["arguments"]
            assert arguments["x-dead-letter-routing-key"] == "exaflow.analysis.dead"
            assert arguments["x-overflow"] == "reject-publish"


def test_reconnect_respects_surviving_execution(monkeypatch):
    async def scenario():
        monkeypatch.setattr(module, "max_concurrent_experiments", lambda: 1)
        runtime = consumer()
        release = asyncio.Event()
        previous = asyncio.create_task(release.wait())
        runtime.handler.executions["previous"] = previous
        execute = AsyncMock(return_value="{}")
        monkeypatch.setattr(handlers.analysis_service, "run_analysis", execute)
        message, connection, events = resources()
        delivery = asyncio.create_task(deliver(runtime, message, connection))
        await asyncio.sleep(0.05)
        execute.assert_not_awaited()
        release.set()
        await asyncio.wait_for(delivery, 2)
        execute.assert_awaited_once()
        assert events == ["publish", "ack"]

    asyncio.run(scenario())


def test_router_has_no_execution_state():
    router = module.AnalysisIntake(RabbitMQSettings(), lambda: True).consumers["router"]
    assert isinstance(router.handler, handlers.AnalysisRouter)
    assert router.limit == 4
    assert router.executor is None
    assert router.health()["active_jobs"] == 0


def test_flower_reconnect_does_not_repeat_reset(monkeypatch):
    reset = AsyncMock()
    monkeypatch.setattr(module.flower_client, "reset", reset)
    monkeypatch.setattr(
        module, "flower", SimpleNamespace(enabled=True, max_concurrent_runs=1)
    )
    worker = module.AnalysisIntake(RabbitMQSettings(), lambda: True).consumers["flower"]
    connect = AsyncMock(side_effect=ConnectionError())
    monkeypatch.setattr(module.aio_pika, "connect", connect)

    async def backoff(delay):
        if connect.await_count == 2:
            worker.stopping = True

    monkeypatch.setattr(asyncio, "sleep", backoff)
    asyncio.run(worker._run())
    reset.assert_awaited_once()
    assert connect.await_count == 2


def test_flower_subscription_and_reply(monkeypatch):
    monkeypatch.setattr(
        module, "flower", SimpleNamespace(enabled=True, max_concurrent_runs=2)
    )
    runtime = module.AnalysisIntake(RabbitMQSettings(), lambda: True)
    flower = runtime.consumers["flower"]
    assert flower.queue_name == "exaflow.analysis.flower"
    assert flower.limit == 2
    monkeypatch.setitem(
        handlers.specifications.enabled_algorithms,
        "sample_algo",
        SimpleNamespace(type=module.AlgorithmType.FLOWER),
    )
    monkeypatch.setattr(
        handlers.analysis_service,
        "run_analysis",
        AsyncMock(return_value='{"n_train":42}'),
    )
    message, channel, events = resources()
    asyncio.run(deliver(flower, message, channel))
    assert events == ["publish", "ack"]
    reply = json.loads(channel.default_exchange.publish.call_args.args[0].body)
    assert reply == {"status": "succeeded", "result": {"n_train": 42}}


def test_saturated_flower_consumer_leaves_native_execution_available(monkeypatch):
    monkeypatch.setattr(
        module, "flower", SimpleNamespace(enabled=True, max_concurrent_runs=1)
    )
    monkeypatch.setitem(
        handlers.specifications.enabled_algorithms,
        "xgboost",
        SimpleNamespace(type=module.AlgorithmType.FLOWER),
    )
    execute = AsyncMock(return_value="{}")
    monkeypatch.setattr(handlers.analysis_service, "run_analysis", execute)

    async def scenario():
        consumers = module.AnalysisIntake(RabbitMQSettings(), lambda: True).consumers
        flower = consumers["flower"]
        release = asyncio.Event()
        flower.handler.executions["running"] = asyncio.create_task(release.wait())
        body = {**ANALYSIS_BODY, "algorithm": {"name": "xgboost", "y": ["x"]}}
        queued, channel, events = resources(body, correlation_id="queued")
        delivery = asyncio.create_task(deliver(flower, queued, channel))
        native, connection, replies = resources(correlation_id="native")
        await deliver(consumers["exareme3"], native, connection)
        assert replies == ["publish", "ack"]
        assert not delivery.done()
        execute.assert_awaited_once()
        assert execute.await_args.args[0].request_id == "native"
        release.set()
        await delivery
        assert events == ["publish", "ack"]
        assert execute.await_args.args[0].request_id == "queued"

    asyncio.run(asyncio.wait_for(scenario(), 2))


@pytest.mark.parametrize(
    "queue, backend",
    [
        ("exareme3", module.AlgorithmType.FLOWER),
        ("flower", module.AlgorithmType.EXAREME3),
    ],
)
def test_executor_rejects_misrouted_request(monkeypatch, queue, backend):
    monkeypatch.setattr(
        module, "flower", SimpleNamespace(enabled=True, max_concurrent_runs=1)
    )
    intake = module.AnalysisIntake(RabbitMQSettings(), lambda: True)
    monkeypatch.setitem(
        handlers.specifications.enabled_algorithms,
        "sample_algo",
        SimpleNamespace(type=backend),
    )
    execute = AsyncMock()
    monkeypatch.setattr(handlers.analysis_service, "run_analysis", execute)
    message, channel, events = resources()
    asyncio.run(deliver(intake.consumers[queue], message, channel))
    execute.assert_not_awaited()
    assert events == ["publish", "ack"]
    reply = json.loads(channel.default_exchange.publish.call_args.args[0].body)
    assert reply["error"]["code"] == "BadRequest"


def test_flower_reset_precedes_subscription(monkeypatch):
    reset = AsyncMock()
    monkeypatch.setattr(module.flower_client, "reset", reset)
    subscribe = AsyncMock()
    monkeypatch.setattr(
        module, "flower", SimpleNamespace(enabled=True, max_concurrent_runs=1)
    )
    worker = module.AnalysisIntake(RabbitMQSettings(), lambda: True).consumers["flower"]
    monkeypatch.setattr(worker, "_subscribe", subscribe)
    reset.side_effect = TimeoutError()
    asyncio.run(worker._run())
    subscribe.assert_not_awaited()
    assert worker.last_error == "TimeoutError"
    reset.side_effect = None
    asyncio.run(worker._run())
    subscribe.assert_awaited_once()


def test_flower_capacity_is_terminal(monkeypatch):
    worker = handlers.AnalysisExecutor(module.AlgorithmType.FLOWER, 1024)
    execute = AsyncMock(side_effect=handlers.FlowerCapacityError())
    monkeypatch.setattr(handlers.analysis_service, "run_analysis", execute)
    reply = asyncio.run(worker._execute(Mock()))
    assert reply.error.code == "flower_capacity_exceeded"
    execute.assert_awaited_once()
