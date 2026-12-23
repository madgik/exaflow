"""Bounded AMQP delivery handling; the broker owns unfinished requests."""

import asyncio
import logging
from collections.abc import Awaitable
from collections.abc import Callable

import aio_pika
from pydantic import TypeAdapter

from exaflow.algorithms.specifications import AlgorithmType
from exaflow.controller import BACKGROUND_LOGGER_NAME
from exaflow.controller.services.analysis_execution import max_concurrent_experiments
from exaflow.controller.services.api.analysis_request_dtos import AnalysisRequestDTO
from exaflow.controller.services.api.analysis_request_dtos import RequestID
from exaflow.controller.services.api.limits import (
    MAX_REQUEST_BODY_BYTES as MAX_REQUEST_BYTES,
)
from exaflow.controller.services.errors import ControllerShuttingDownError
from exaflow.controller.services.flower import client as flower_client
from exaflow.controller.services.flower.settings import settings as flower
from exaflow.controller.services.rabbitmq.handlers import AnalysisExecutor
from exaflow.controller.services.rabbitmq.handlers import AnalysisRouter
from exaflow.controller.services.rabbitmq.handlers import error_summary
from exaflow.controller.services.rabbitmq.handlers import failure
from exaflow.controller.services.rabbitmq.settings import RabbitMQSettings
from exaflow.logging_utils import safe_log_value

LOGGER = logging.getLogger(BACKGROUND_LOGGER_NAME)
REQUEST_ID_ADAPTER = TypeAdapter(RequestID)


def parse_analysis_request(message) -> AnalysisRequestDTO:
    request_id = REQUEST_ID_ADAPTER.validate_python(message.correlation_id)
    request = AnalysisRequestDTO.model_validate_json(message.body)
    if request.request_id is not None and request.request_id != request_id:
        raise ValueError("Conflicting request identifiers")
    request.request_id = request_id
    return request


class RabbitMQConsumer:
    def __init__(
        self,
        settings: RabbitMQSettings,
        landscape_ready: Callable[[], bool],
        *,
        queue_name: str,
        limit: int,
        handler: AnalysisRouter | AnalysisExecutor,
        startup: Callable[[], Awaitable[None]] | None = None,
    ):
        self.queue_name = queue_name
        self.limit = limit
        self.handler = handler
        self.startup = startup
        self.settings = settings
        self.landscape_ready = landscape_ready
        self.connection = None
        self.publish_connection = None
        self._publish_lock = asyncio.Lock()
        self.runner = None
        self.iterator = None
        self.finish = asyncio.Event()
        self.retry_stop = asyncio.Event()
        self.consuming = False
        self.stopping = False
        self.last_error = None
        self.deliveries: set[asyncio.Task] = set()

    @property
    def executor(self) -> AnalysisExecutor | None:
        return self.handler if isinstance(self.handler, AnalysisExecutor) else None

    def start(self):
        if self.settings.enabled:
            self.runner = asyncio.create_task(self._run(), name="rabbitmq-consumer")

    def health(self) -> dict:
        # Same keys as /healthcheck/rabbitmq. connected covers both AMQP
        # connections: a blocked or dropped publisher cannot complete work.
        return {
            "enabled": self.settings.enabled,
            "connected": self._amqp_open(self.connection)
            and self._amqp_open(self.publish_connection),
            "consuming": self.consuming,
            "active_jobs": self.executor.active_jobs if self.executor else 0,
            "last_error": self.last_error,
        }

    def _amqp_open(self, connection):
        if connection is None:
            return False
        try:
            if connection.is_closed:
                return False
            connected = getattr(connection, "connected", None)
            if isinstance(connected, asyncio.Event) and not connected.is_set():
                return False
            if hasattr(connection, "transport"):
                transport = connection.transport
                if transport is None:
                    return False
                underlay = getattr(transport, "connection", None)
                if underlay is not None and underlay.is_closed:
                    return False
            return True
        except Exception:
            return False

    def _publish_connection_failed(self, exc, used_connection=None):
        target = (
            used_connection if used_connection is not None else self.publish_connection
        )
        if not self._amqp_open(target):
            return True
        if isinstance(exc, BaseExceptionGroup) and exc.exceptions:
            exc = exc.exceptions[0]
        # ConnectionClosed is a ConnectionError. Channel and timeout errors are not.
        return isinstance(exc, ConnectionError)

    async def _close_amqp(self, connection):
        if connection is None:
            return
        try:
            if connection.is_closed:
                return
            await asyncio.wait_for(connection.close(), self.settings.operation_timeout)
        except Exception as exc:
            # The exception text can include the AMQP URL.
            LOGGER.warning("RabbitMQ connection close failed (%s)", type(exc).__name__)

    async def _ensure_publish_connection(self):
        # Memory and disk alarms block publishers. Acknowledgements stay on
        # self.connection so connection.blocked cannot stall basic.ack.
        async with self._publish_lock:
            if self.stopping:
                raise ConnectionError("RabbitMQ publisher is stopping")
            if self._amqp_open(self.publish_connection):
                return self.publish_connection
            stale = self.publish_connection
            self.publish_connection = None
            await self._close_amqp(stale)
            if self.stopping:
                raise ConnectionError("RabbitMQ publisher is stopping")
            connection = await asyncio.wait_for(
                aio_pika.connect(
                    self.settings.url,
                    timeout=self.settings.operation_timeout,
                    heartbeat=30,
                    client_properties={"connection_name": "exaflow-analysis-publisher"},
                ),
                self.settings.operation_timeout,
            )
            try:
                if self.stopping:
                    raise ConnectionError("RabbitMQ publisher is stopping")
                self.publish_connection = connection
            except BaseException:
                await self._close_amqp(connection)
                raise
            return connection

    async def _retire_publish_connection(self, failed):
        if failed is None:
            return
        async with self._publish_lock:
            if self.publish_connection is not failed:
                return
            self.publish_connection = None
            await self._close_amqp(failed)

    async def _open_reply_channel(self, connection):
        return await asyncio.wait_for(
            connection.channel(
                publisher_confirms=True,
                on_return_raises=True,
            ),
            self.settings.operation_timeout,
        )

    async def _declare_queues(self, channel):
        common = {
            "x-queue-type": "quorum",
            "x-max-length-bytes": self.settings.queue_max_bytes,
            "x-overflow": "reject-publish",
        }
        await channel.declare_queue(
            self.settings.dead_letter_queue,
            durable=True,
            arguments={**common, "x-message-ttl": self.settings.dead_letter_ttl_ms},
        )
        queues = {}
        for name in self.settings.analysis_queues:
            queues[name] = await channel.declare_queue(
                name,
                durable=True,
                arguments={
                    **common,
                    "x-dead-letter-exchange": "",
                    "x-dead-letter-routing-key": self.settings.dead_letter_queue,
                    "x-dead-letter-strategy": "at-least-once",
                },
            )
        return queues[self.queue_name]

    async def _wait_for_delivery_capacity(self):
        # A new subscription has fresh prefetch credit while old work may survive.
        while not self.stopping:
            pending = {task for task in self.deliveries if not task.done()}
            if len(pending) < self.limit:
                return
            await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)

    async def _run(self):
        # Startup runs once. Reconnecting must never reset live Flower jobs.
        if self.startup:
            try:
                await self.startup()
            except Exception as exc:
                self.last_error = error_summary(exc)
                LOGGER.error(
                    "RabbitMQ startup failed for %s (%s)",
                    self.queue_name,
                    self.last_error,
                )
                return
        await self._subscribe()

    async def _subscribe(self):
        delay = 1
        while not self.stopping:
            try:
                while not self.stopping and not self.landscape_ready():
                    await asyncio.sleep(0.1)
                if self.stopping:
                    return
                self.connection = await aio_pika.connect(
                    self.settings.url,
                    timeout=self.settings.operation_timeout,
                    heartbeat=30,
                    client_properties={"connection_name": "exaflow-analysis-consumer"},
                )
                async with self.connection:
                    await self._ensure_publish_connection()
                    async with asyncio.timeout(self.settings.operation_timeout):
                        channel = await self.connection.channel(
                            publisher_confirms=True,
                            on_return_raises=True,
                        )
                        await channel.set_qos(prefetch_count=self.limit)
                        queue = await self._declare_queues(channel)
                    self.iterator = queue.iterator()
                    async with self.iterator as messages:
                        self.consuming = True
                        self.last_error = None
                        delay = 1
                        LOGGER.info("RabbitMQ consumer connected")
                        async with asyncio.TaskGroup() as tasks:
                            monitor = tasks.create_task(
                                self._monitor_subscription(queue)
                            )
                            try:
                                async for message in messages:
                                    if self.stopping:
                                        break
                                    await self._wait_for_delivery_capacity()
                                    if self.stopping:
                                        break
                                    task = asyncio.create_task(
                                        self.handle(message, self.connection)
                                    )
                                    self.deliveries.add(task)
                                    task.add_done_callback(self._delivery_done)
                            finally:
                                monitor.cancel()
                    if self.stopping:
                        await self.finish.wait()
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                # Exception text can include credentials or broker message bodies.
                self.last_error = type(exc).__name__
                LOGGER.warning(
                    "RabbitMQ connection unavailable (%s)", error_summary(exc)
                )
            finally:
                self.consuming = False
                self.iterator = None
                if self.executor:
                    self.executor.completed.prune()
            if not self.stopping:
                await asyncio.sleep(delay)
                delay = min(delay * 2, 30)

    async def _monitor_subscription(self, queue):
        # aiormq consumes Basic.Cancel without waking QueueIterator. This process
        # owns the sole subscription, so zero consumers means it must resubscribe.
        while not self.stopping:
            await asyncio.sleep(1)
            if self.executor:
                self.executor.completed.prune()
            if self.stopping:
                return
            try:
                declaration = await queue.declare(
                    timeout=self.settings.operation_timeout
                )
                if declaration.consumer_count == 0:
                    raise ConnectionError("RabbitMQ subscription cancelled")
            except Exception:
                self.consuming = False
                raise
            if not self._amqp_open(self.publish_connection):
                try:
                    await self._ensure_publish_connection()
                except Exception as exc:
                    self.last_error = type(exc).__name__
                    LOGGER.warning(
                        "RabbitMQ publisher connection unavailable (%s)",
                        error_summary(exc),
                    )

    def _delivery_done(self, task):
        self.deliveries.discard(task)
        if not task.cancelled() and task.exception() is not None:
            LOGGER.error(
                "RabbitMQ delivery task failed (%s)", type(task.exception()).__name__
            )

    def _delivery_available(self, message, connection):
        try:
            return self._amqp_open(connection) and not message.channel.is_closed
        except aio_pika.exceptions.ChannelInvalidStateError:
            return False

    async def _close_reply_channel(self, channel):
        if channel is not None:
            try:
                await asyncio.wait_for(channel.close(), self.settings.operation_timeout)
            except Exception as exc:
                LOGGER.warning(
                    "RabbitMQ reply channel close failed (%s)", error_summary(exc)
                )

    async def _retry(self, delay):
        try:
            await asyncio.wait_for(self.retry_stop.wait(), delay)
        except TimeoutError:
            pass

    async def _settle(self, message, request_id, *, reject=False):
        try:
            await asyncio.wait_for(
                message.reject(requeue=False) if reject else message.ack(),
                self.settings.operation_timeout,
            )
        except Exception as exc:
            LOGGER.warning("RabbitMQ settlement interrupted (%s)", error_summary(exc))
            # A failed consumer-channel write is an actual transport failure.
            # Retain completed replies while recovery requeues its deliveries.
            try:
                await asyncio.wait_for(
                    message.channel.close(), self.settings.operation_timeout
                )
            except Exception as close_error:
                LOGGER.warning(
                    "RabbitMQ delivery channel close failed (%s)",
                    error_summary(close_error),
                )
        else:
            if self.executor:
                self.executor.completed.discard(request_id)

    async def _dispatch(self, message, channel):
        if len(message.body) > MAX_REQUEST_BYTES:
            reply = failure("request_too_large", "Request exceeds 16 MiB.")
            return None, reply.encode(self.settings.max_result_bytes)
        try:
            request = parse_analysis_request(message)
        except ValueError:
            reply = failure(
                "invalid_request",
                "Request does not match the analysis schema or identifiers.",
            )
            return None, reply.encode(self.settings.max_result_bytes)

        if isinstance(self.handler, AnalysisRouter):
            reply = await self.handler.forward(request, message, channel)
            return None, reply.encode(self.settings.max_result_bytes) if reply else None
        return await self.handler.dispatch(
            request,
            redelivered=message.redelivered,
            limit=self.limit,
            stopping=self.retry_stop,
        )

    async def handle(self, message, connection):
        request_id = message.correlation_id
        execution = None
        publish_connection = None
        channel = None
        body = None
        delay = 1
        try:
            if (
                not request_id
                or not message.reply_to
                or message.reply_to in self.settings.analysis_queues
                or message.reply_to == self.settings.dead_letter_queue
            ):
                await self._settle(message, request_id, reject=True)
                return
            while self._delivery_available(message, connection):
                try:
                    publish_connection = await self._ensure_publish_connection()
                    channel = await self._open_reply_channel(publish_connection)
                    # A missing queue closes this isolated reply channel only.
                    await channel.declare_queue(
                        message.reply_to,
                        passive=True,
                        timeout=self.settings.operation_timeout,
                    )
                    if body is None:
                        execution, body = await self._dispatch(message, channel)
                        if execution is not None:
                            body = await asyncio.shield(execution)
                    if not self._delivery_available(message, connection):
                        return
                    if body is None:
                        # The router already confirmed the executor handoff.
                        await self._settle(message, request_id)
                        return
                    await channel.default_exchange.publish(
                        aio_pika.Message(
                            body=body,
                            content_type="application/json",
                            correlation_id=request_id,
                            delivery_mode=aio_pika.DeliveryMode.PERSISTENT,
                            expiration=self.settings.reply_ttl_ms / 1000,
                        ),
                        routing_key=message.reply_to,
                        mandatory=True,
                        timeout=self.settings.publish_timeout,
                    )
                except aio_pika.exceptions.ChannelNotFoundEntity as exc:
                    LOGGER.warning(
                        "RabbitMQ reply destination unavailable request_id=%s (%s)",
                        safe_log_value(request_id),
                        error_summary(exc),
                    )
                    await self._settle(message, request_id, reject=True)
                    return
                except aio_pika.exceptions.DeliveryError as exc:
                    # Both mandatory returns and broker nacks are terminal for
                    # this request; neither invalidates the consuming channel.
                    LOGGER.warning(
                        "RabbitMQ reply rejected request_id=%s (%s)",
                        safe_log_value(request_id),
                        type(exc).__name__,
                    )
                    await self._settle(message, request_id, reject=True)
                    return
                except ControllerShuttingDownError:
                    return
                except Exception as exc:
                    self.last_error = type(exc).__name__
                    LOGGER.warning(
                        "RabbitMQ delivery interrupted request_id=%s (%s)",
                        safe_log_value(request_id),
                        error_summary(exc),
                    )
                    await self._close_reply_channel(channel)
                    channel = None
                    # A dropped publisher is replaced in place. Completed replies
                    # stay cached, and the consuming connection keeps its deliveries.
                    if (
                        publish_connection is not None
                        and self._publish_connection_failed(exc, publish_connection)
                    ):
                        await self._retire_publish_connection(publish_connection)
                    publish_connection = None
                    if self.stopping or not self._delivery_available(
                        message, connection
                    ):
                        return
                    await self._retry(delay)
                    if self.stopping:
                        return
                    delay = min(delay * 2, 30)
                else:
                    await self._settle(message, request_id)
                    return
        except asyncio.CancelledError:
            raise
        finally:
            if execution is not None:
                self.executor.release(request_id, execution)
            await self._close_reply_channel(channel)

    async def drain(self):
        self.stopping = True
        self.retry_stop.set()
        self.consuming = False
        if self.iterator is not None:
            try:
                await asyncio.wait_for(
                    self.iterator.close(), self.settings.operation_timeout
                )
            except Exception as exc:
                LOGGER.warning("RabbitMQ intake stop failed (%s)", type(exc).__name__)
        if self.deliveries:
            await asyncio.wait(
                self.deliveries, timeout=self.settings.shutdown_drain_timeout
            )

    async def close(self):
        self.stopping = True
        self.retry_stop.set()
        self.finish.set()
        tasks = set(self.deliveries)
        if self.executor:
            tasks.update(self.executor.close())
        if self.runner is not None:
            tasks.add(self.runner)
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.wait(tasks, timeout=self.settings.operation_timeout)
        # One operation_timeout budget for both closes; gather keeps them concurrent.
        consumer_connection = self.connection
        publisher_connection = self.publish_connection
        await asyncio.gather(
            self._close_amqp(consumer_connection),
            self._close_amqp(publisher_connection),
        )


class AnalysisIntake:
    """Supervise independent subscriptions within one controller shutdown budget."""

    def __init__(self, settings, landscape_ready):
        self.settings = settings
        self.consumers = {
            "router": RabbitMQConsumer(
                settings,
                landscape_ready,
                queue_name=settings.request_queue,
                limit=4,
                handler=AnalysisRouter(settings),
            ),
            "exareme3": RabbitMQConsumer(
                settings,
                landscape_ready,
                queue_name=settings.native_queue,
                limit=max_concurrent_experiments(),
                handler=AnalysisExecutor(
                    AlgorithmType.EXAREME3, settings.max_result_bytes
                ),
            ),
        }
        if flower.enabled:
            self.consumers["flower"] = RabbitMQConsumer(
                settings,
                landscape_ready,
                queue_name=settings.flower_queue,
                limit=flower.max_concurrent_runs,
                handler=AnalysisExecutor(
                    AlgorithmType.FLOWER, settings.max_result_bytes
                ),
                startup=flower_client.reset,
            )

    def start(self):
        for consumer in self.consumers.values():
            consumer.start()

    def health(self):
        states = {name: worker.health() for name, worker in self.consumers.items()}
        return {
            "enabled": self.settings.enabled,
            "connected": all(state["connected"] for state in states.values()),
            "consuming": all(state["consuming"] for state in states.values()),
            "active_jobs": sum(state["active_jobs"] for state in states.values()),
            "last_error": next(
                (
                    state["last_error"]
                    for state in states.values()
                    if state["last_error"]
                ),
                None,
            ),
            "consumers": states,
        }

    async def drain(self):
        await asyncio.gather(*(worker.drain() for worker in self.consumers.values()))

    async def close(self):
        await asyncio.gather(*(worker.close() for worker in self.consumers.values()))
