"""Real AMQP transport against the kind deployment, never a mocked broker."""

import asyncio
import json
import os
import subprocess
import time
from pathlib import Path
from uuid import uuid4

import aio_pika
import numpy as np
import pytest
import requests

from tests.algorithm_validation_tests.exareme3.helpers import (
    build_analysis_request_payload,
)
from tests.prod_env_tests.analysis_client import broker
from tests.prod_env_tests.analysis_client import ready
from tests.prod_env_tests.analysis_client import receive
from tests.prod_env_tests.analysis_client import submit


def payload():
    cases = json.loads(
        (Path(__file__).parent / "expected/pca_expected.json").read_text()
    )
    body = build_analysis_request_payload("pca", cases["test_cases"][0]["input"])
    body["request_id"] = uuid4().hex
    return body


def test_queue_pca_matches_reference_and_repeat_request_gets_fresh_aggregation_context():
    async def scenario():
        body = payload()
        expected = json.loads(
            (Path(__file__).parent / "expected/pca_expected.json").read_text()
        )["test_cases"][0]["output"]
        async with broker() as (_, channel, replies):
            for _ in range(2):
                await submit(channel, replies, body)
                message = await receive(replies)
                assert message.correlation_id == body["request_id"]
                result = json.loads(message.body)
                assert result["status"] == "succeeded", result
                actual = result["result"]
                assert actual["n_obs"] == expected["n_obs"]
                assert actual["variables"] == body["algorithm"]["y"]
                np.testing.assert_allclose(
                    [c["explained_variance"] for c in actual["components"]],
                    expected["eigen_vals"],
                    rtol=1e-6,
                    atol=1e-9,
                )
        assert (
            await asyncio.to_thread(
                requests.get, "http://127.0.0.1:5100/livez", timeout=5
            )
        ).status_code == 200

    asyncio.run(scenario())


@pytest.mark.parametrize("malformed", [False, True])
def test_queue_validation_failures_are_terminal_replies(malformed):
    async def scenario():
        body = payload()
        if malformed:
            body = {"request_id": body["request_id"]}
        else:
            body["algorithm"]["name"] = "does_not_exist"
        async with broker() as (_, channel, replies):
            await submit(channel, replies, body)
            reply = json.loads((await receive(replies)).body)
            assert reply["status"] == "failed"
            assert reply["error"]["code"] == (
                "invalid_request" if malformed else "BadRequest"
            )

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "routing_error", ["missing_id", "absent_queue", "deleted_queue"]
)
def test_bad_routing_goes_to_real_dead_letter_queue(routing_error):
    async def scenario():
        async with broker() as (_, channel, replies):
            properties = {"correlation_id": None}
            if routing_error != "missing_id":
                destination = f"exaflow.tests.deleted.{uuid4().hex}"
                if routing_error == "deleted_queue":
                    deleted = await channel.declare_queue(destination, durable=True)
                    await deleted.delete()
                properties = {"reply_to": destination}
            sent = await submit(channel, replies, payload(), **properties)
            dead = await channel.get_queue("exaflow.analysis.dead", ensure=True)
            received = await receive(
                dead, lambda m: m.message_id == sent.message_id, timeout=30
            )
            assert received.body == sent.body
            assert received.headers["x-death"]

    asyncio.run(scenario())


def test_full_reply_queue_dead_letters_only_its_request():
    async def scenario():
        async with broker({"x-max-length": 1}) as (_, channel, full):
            await channel.default_exchange.publish(
                aio_pika.Message(
                    b"occupied", delivery_mode=aio_pika.DeliveryMode.PERSISTENT
                ),
                routing_key=full.name,
                mandatory=True,
                timeout=10,
            )
            async with broker() as (_, other_channel, replies):
                failed = await submit(channel, full, payload())
                successful = await submit(other_channel, replies, payload())
                dead = await channel.get_queue("exaflow.analysis.dead", ensure=True)
                rejected, response = await asyncio.gather(
                    receive(
                        dead, lambda message: message.message_id == failed.message_id
                    ),
                    receive(
                        replies,
                        lambda message: (
                            message.correlation_id == successful.correlation_id
                        ),
                    ),
                )
                assert json.loads(response.body)["status"] == "succeeded"
                assert rejected.body == failed.body
                # Delivery counters on a DLQ message are not execution counters.
                # Check the source queue's explicit rejection, not a broker-
                # dependent x-delivery-count value or delivery-limit exhaustion.
                death = rejected.headers["x-death"][0]
                assert death["queue"] == "exaflow.analysis.exareme3"
                assert death["reason"] == "rejected"
                assert death["count"] == 1
                occupied = await full.get(timeout=5)
                assert occupied.body == b"occupied"
                await occupied.ack()
        await ready()

    asyncio.run(scenario())


async def kubectl(*args):
    return await asyncio.to_thread(
        subprocess.run,
        ["kubectl", *args],
        check=True,
        capture_output=True,
        text=True,
        timeout=180,
    )


async def restore_controller():
    await kubectl("scale", "deployment/exaflow-controller-deployment", "--replicas=1")
    await kubectl(
        "rollout",
        "status",
        "deployment/exaflow-controller-deployment",
        "--timeout=180s",
    )
    await ready()


@pytest.mark.skipif(
    os.environ.get("RABBITMQ_TEST_RECOVERY") != "1",
    reason="Requires exclusive ownership of the production test deployment",
)
def test_redelivery_survives_broker_restart_and_controller_replacement():
    async def scenario():
        await ready()
        async with broker() as (connection, channel, replies):
            broker_stopped = False
            try:
                await kubectl(
                    "scale", "deployment/exaflow-controller-deployment", "--replicas=0"
                )
                deadline = time.monotonic() + 180
                while True:
                    pods = await kubectl(
                        "get", "pods", "-l", "app=exaflow-controller", "-o", "json"
                    )
                    if not json.loads(pods.stdout)["items"]:
                        break
                    assert time.monotonic() < deadline, "Controller did not stop"
                    await asyncio.sleep(0.5)
                sent = await submit(channel, replies, payload())
                delivery_channel = await connection.channel()
                requests_queue = await delivery_channel.get_queue(
                    "exaflow.analysis.requests", ensure=True
                )
                # Simulate loss of an unacknowledged delivery before restarting the broker.
                held = await requests_queue.get(timeout=5)
                assert held.correlation_id == sent.correlation_id
                await delivery_channel.close()
                broker_stopped = True
                await kubectl(
                    "exec", "exaflow-rabbitmq-0", "--", "rabbitmqctl", "stop_app"
                )
                await kubectl(
                    "exec", "exaflow-rabbitmq-0", "--", "rabbitmqctl", "start_app"
                )
                broker_stopped = False
                await kubectl(
                    "rollout",
                    "status",
                    "statefulset/exaflow-rabbitmq",
                    "--timeout=120s",
                )
                await asyncio.wait_for(connection.ready(), 30)
            finally:
                try:
                    if broker_stopped:
                        await kubectl(
                            "exec",
                            "exaflow-rabbitmq-0",
                            "--",
                            "rabbitmqctl",
                            "start_app",
                        )
                finally:
                    await restore_controller()
            result = await receive(replies)
            assert result.correlation_id == sent.correlation_id
            assert json.loads(result.body)["status"] == "succeeded"

    asyncio.run(scenario())
