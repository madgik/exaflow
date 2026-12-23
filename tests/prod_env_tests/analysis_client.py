"""RabbitMQ analysis client for the production test deployment."""

import asyncio
import json
import os
import time
from contextlib import asynccontextmanager
from uuid import uuid4

import aio_pika
import requests

from tests.algorithm_validation_tests.exareme3.helpers import (
    build_analysis_request_payload,
)

DEFAULT_REPLY_TIMEOUT = 180


async def ready():
    deadline = time.monotonic() + 120
    while time.monotonic() < deadline:
        try:
            response = await asyncio.to_thread(
                requests.get,
                "http://127.0.0.1:5100/healthcheck/rabbitmq",
                timeout=5,
            )
            if response.status_code == 200 and response.json()["consuming"]:
                return
        except requests.RequestException:
            pass
        await asyncio.sleep(0.5)
    raise AssertionError("Controller AMQP consumer did not become ready")


@asynccontextmanager
async def broker(reply_arguments=None):
    connection = await aio_pika.connect_robust(
        os.environ["RABBITMQ_TEST_URL"], timeout=10
    )
    channel = await connection.channel(publisher_confirms=True, on_return_raises=True)
    replies = await channel.declare_queue(
        f"exaflow.tests.replies.{uuid4().hex}",
        durable=True,
        arguments={
            "x-message-ttl": 86400000,
            "x-expires": 3600000,
            "x-max-length-bytes": 268435456,
            "x-overflow": "reject-publish",
            **(reply_arguments or {}),
        },
    )
    try:
        yield connection, channel, replies
    finally:
        try:
            await asyncio.wait_for(replies.delete(if_unused=False, if_empty=False), 10)
        finally:
            await asyncio.wait_for(connection.close(), 10)


async def submit(channel, replies, body, **properties):
    request_id = body.get("request_id") or uuid4().hex
    message = aio_pika.Message(
        json.dumps(body).encode(),
        content_type="application/json",
        delivery_mode=aio_pika.DeliveryMode.PERSISTENT,
        correlation_id=request_id,
        reply_to=replies.name,
        message_id=uuid4().hex,
    )
    for key, value in properties.items():
        setattr(message, key, value)
    await channel.default_exchange.publish(
        message,
        routing_key="exaflow.analysis.requests",
        mandatory=True,
        timeout=10,
    )
    return message


async def receive(queue, predicate=lambda message: True, timeout=DEFAULT_REPLY_TIMEOUT):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        message = await queue.get(fail=False, timeout=5)
        if message is not None:
            if predicate(message):
                await message.ack()
                return message
            # Leave unrelated dead letters unacknowledged; channel closure restores them.
        await asyncio.sleep(0.1)
    raise AssertionError(f"Expected broker message did not arrive within {timeout}s")


def submit_analysis(body, *, reply_timeout=DEFAULT_REPLY_TIMEOUT):
    async def request():
        async with broker() as (_, channel, replies):
            sent = await submit(channel, replies, body)
            reply = await receive(replies, timeout=reply_timeout)
            assert reply.correlation_id == sent.correlation_id
            return json.loads(reply.body)

    return asyncio.run(request())


def analysis_request(
    algorithm, input, drop_na=True, *, reply_timeout=DEFAULT_REPLY_TIMEOUT
):
    return submit_analysis(
        build_analysis_request_payload(algorithm, input, drop_na),
        reply_timeout=reply_timeout,
    )


def parse_response(reply):
    assert reply["status"] == "succeeded", reply.get("error")
    return reply["result"]


def assert_failure(reply, code):
    assert reply["status"] == "failed"
    assert reply["error"]["code"] == code, reply["error"]
    return reply["error"]["message"]
