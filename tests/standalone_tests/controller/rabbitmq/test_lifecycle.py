import asyncio
from types import SimpleNamespace

from exaflow import AttrDict
from exaflow.controller.http import app as app_module
from exaflow.controller.services.rabbitmq.consumer import AnalysisIntake
from exaflow.controller.services.rabbitmq.settings import RabbitMQSettings
from tests.standalone_tests.controller.asgi_client import controller_client


def test_lifespan_stops_consumer_before_controller_shutdown_and_always_closes(
    monkeypatch,
):
    events = []

    class Consumer:
        def __init__(self, settings, readiness):
            assert not settings.enabled

        def start(self):
            events.append("start-consumer")

        async def drain(self):
            events.append("drain-consumer")

        async def close(self):
            events.append("close-consumer")

    async def startup():
        events.append("start-controller")

    async def shutdown():
        events.append("stop-controller")
        raise RuntimeError("shutdown failed")

    monkeypatch.setattr(app_module, "ctrl_config", AttrDict({}))
    monkeypatch.setattr(app_module, "AnalysisIntake", Consumer)
    monkeypatch.setattr(app_module.endpoints, "startup", startup)
    monkeypatch.setattr(app_module.endpoints, "shutdown", shutdown)

    async def scenario():
        import pytest

        with pytest.raises(RuntimeError, match="shutdown failed"):
            async with app_module.lifespan(app_module.app):
                pass

    previous = getattr(app_module.app.state, "rabbitmq", None)
    try:
        asyncio.run(scenario())
    finally:
        app_module.app.state.rabbitmq = previous
    assert events == [
        "start-controller",
        "start-consumer",
        "drain-consumer",
        "stop-controller",
        "close-consumer",
    ]


def test_broker_health_does_not_fail_http_liveness():
    async def scenario():
        runtime = AnalysisIntake(
            RabbitMQSettings(enabled=True, url="amqp://localhost"), lambda: False
        ).consumers["exareme3"]
        previous = getattr(app_module.app.state, "rabbitmq", None)
        app_module.app.state.rabbitmq = runtime
        try:
            async with controller_client(app_module.app) as client:
                assert (await client.get("/livez")).status_code == 200
                response = await client.get("/healthcheck/rabbitmq")
                assert response.status_code == 503
                body = response.json()
                assert body["active_jobs"] == 0
                assert set(body) == {
                    "enabled",
                    "connected",
                    "consuming",
                    "active_jobs",
                    "last_error",
                }
                runtime.connection = SimpleNamespace(is_closed=False)
                runtime.consuming = True
                # The consumer socket alone is not ready while the publisher is down.
                assert (await client.get("/healthcheck/rabbitmq")).status_code == 503
                runtime.publish_connection = SimpleNamespace(is_closed=False)
                ready = await client.get("/healthcheck/rabbitmq")
                assert ready.status_code == 200
                assert ready.json()["connected"] is True
                assert ready.json()["consuming"] is True
        finally:
            app_module.app.state.rabbitmq = previous

    asyncio.run(scenario())


def test_exclusive_intake_and_independent_subscription_health(monkeypatch):
    from tests.standalone_tests.controller.analysis_support import ANALYSIS_BODY

    async def scenario():
        runtime = AnalysisIntake(
            RabbitMQSettings(enabled=True, url="amqp://localhost"), lambda: True
        )
        monkeypatch.setattr(app_module.app.state, "rabbitmq", runtime, raising=False)
        async with controller_client(app_module.app) as client:
            response = await client.post("/analysis", json=ANALYSIS_BODY)
            assert response.status_code == 503
            assert "RabbitMQ" in response.text
            assert (await client.get("/specifications/algorithms")).status_code == 200
            for worker in runtime.consumers.values():
                worker.connection = SimpleNamespace(is_closed=False)
                worker.publish_connection = SimpleNamespace(is_closed=False)
                worker.consuming = True
            assert (await client.get("/healthcheck/rabbitmq")).status_code == 200
            runtime.consumers["router"].consuming = False
            health = await client.get("/healthcheck/rabbitmq")
            assert health.status_code == 503
            assert health.json()["consumers"]["exareme3"]["consuming"]

    asyncio.run(scenario())
