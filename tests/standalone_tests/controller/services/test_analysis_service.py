"""Analysis orchestration lives in a service function, not the route."""

import asyncio
from contextlib import asynccontextmanager

from exaflow.controller.services import analysis_service
from exaflow.controller.services.analysis_service import run_analysis
from tests.standalone_tests.controller.analysis_support import analysis_request


def test_run_analysis_validates_then_executes_while_tracked(monkeypatch):
    entered = {"value": False}
    seen = {}

    @asynccontextmanager
    async def slot():
        entered["value"] = True
        yield

    class _Strategy:
        async def execute(self):
            assert entered["value"]
            return '{"result": 1}'

    def validate(**kwargs):
        seen["dto"] = kwargs["analysis_request_dto"]
        seen["aggregator"] = kwargs["worker_landscape_aggregator"]
        return prepared_analysis

    aggregator = object()
    prepared_analysis = object()
    request = analysis_request()
    monkeypatch.setattr(analysis_service, "track_analysis", slot)
    monkeypatch.setattr(analysis_service, "validate_analysis_request", validate)

    def strategy(dto, *, prepared):
        assert dto is request
        assert prepared is prepared_analysis
        return _Strategy()

    monkeypatch.setattr(analysis_service, "get_algorithm_execution_strategy", strategy)
    monkeypatch.setattr(
        analysis_service, "get_worker_landscape_aggregator", lambda: aggregator
    )

    body = asyncio.run(run_analysis(request))

    assert body == '{"result": 1}'
    assert entered["value"]
    assert seen["dto"] is request
    assert seen["aggregator"] is aggregator


def test_analysis_tracks_validation_and_execution(monkeypatch):
    events = []

    @asynccontextmanager
    async def slot():
        events.append("admit")
        yield

    class Strategy:
        async def execute(self):
            events.append("execute")
            return "{}"

    def validate(**kwargs):
        events.append("validate")

    def strategy(dto, *, prepared):
        events.append("strategy")
        return Strategy()

    monkeypatch.setattr(analysis_service, "track_analysis", slot)
    monkeypatch.setattr(
        analysis_service, "get_worker_landscape_aggregator", lambda: object()
    )
    monkeypatch.setattr(analysis_service, "validate_analysis_request", validate)
    monkeypatch.setattr(analysis_service, "get_algorithm_execution_strategy", strategy)
    assert asyncio.run(run_analysis(analysis_request())) == "{}"
    assert events == ["admit", "validate", "strategy", "execute"]
