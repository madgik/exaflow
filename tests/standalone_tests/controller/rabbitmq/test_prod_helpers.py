"""Catch production request and recovery-harness regressions without a cluster."""

import json
import subprocess
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from exaflow import exareme3_algorithm_classes
from exaflow.controller.services.api.analysis_request_dtos import AnalysisRequestDTO
from exaflow.controller.services.api.analysis_request_validator import (
    _validate_required_preprocessing,
)
from tests.algorithm_validation_tests.exareme3 import helpers
from tests.prod_env_tests import analysis_client
from tests.prod_env_tests import test_rabbitmq_analysis as prod
from tests.prod_env_tests import test_xgboost as prod_xgboost


@pytest.mark.parametrize("mismatched_id", [False, True])
def test_production_pca_submission_checks_reply_id(monkeypatch, mismatched_id):
    body = prod.payload()
    request = AnalysisRequestDTO.model_validate(body)
    _validate_required_preprocessing(
        exareme3_algorithm_classes["pca"].get_specification(),
        request.preprocessing,
    )
    publish = AsyncMock()
    channel = SimpleNamespace(default_exchange=SimpleNamespace(publish=publish))
    result = {"status": "succeeded", "result": {"n_obs": 10}}
    reply = SimpleNamespace(
        correlation_id="wrong" if mismatched_id else body["request_id"],
        body=json.dumps(result).encode(),
        ack=AsyncMock(),
    )
    replies = SimpleNamespace(name="replies", get=AsyncMock(return_value=reply))

    @asynccontextmanager
    async def broker():
        yield None, channel, replies

    monkeypatch.setattr(analysis_client, "broker", broker)
    if mismatched_id:
        with pytest.raises(AssertionError):
            analysis_client.analysis_request("pca", body)
        return
    response = analysis_client.analysis_request("pca", body)
    assert analysis_client.parse_response(response) == result["result"]
    publish.assert_awaited_once()
    assert publish.call_args.kwargs["routing_key"] == "exaflow.analysis.requests"
    sent = publish.call_args.args[0]
    assert sent.correlation_id == body["request_id"]
    assert sent.reply_to == replies.name
    assert json.loads(sent.body) == body
    reply.ack.assert_awaited_once()
    steps = [step.name for step in request.preprocessing]
    assert steps.count("missing_values_handler") == 1


def test_xgboost_reply_wait_covers_execution_and_broker_publishes(monkeypatch):
    @asynccontextmanager
    async def broker():
        yield None, None, None

    receive = AsyncMock(side_effect=TimeoutError("stop at reply wait"))
    monkeypatch.setattr(analysis_client, "broker", broker)
    monkeypatch.setattr(analysis_client, "submit", AsyncMock())
    monkeypatch.setattr(analysis_client, "receive", receive)
    monkeypatch.setattr(
        prod_xgboost.yaml,
        "safe_load",
        lambda _: {"flower": {"timeout": 500}, "rabbitmq": {"publish_timeout": 20}},
    )
    with pytest.raises(TimeoutError, match="stop at reply wait"):
        prod_xgboost.test_xgboost()
    receive.assert_awaited_once_with(None, timeout=540)
    with pytest.raises(TimeoutError, match="stop at reply wait"):
        analysis_client.analysis_request("pca", prod.payload())
    receive.assert_awaited_with(None, timeout=180)


def test_default_missing_values_step_covers_source_columns_outside_algorithm_inputs():
    payload = {
        "inputdata": {"variables": ["feature", "outcome", "extra"]},
        "algorithm": {"x": ["feature"], "y": ["outcome"]},
    }

    request = helpers.build_analysis_request_payload("linear_regression", payload)

    assert request["preprocessing"] == [
        {
            "name": "missing_values_handler",
            "variables": ["feature", "outcome", "extra"],
            "parameters": {
                "strategies": {"feature": "drop", "outcome": "drop", "extra": "drop"}
            },
        }
    ]


@pytest.mark.parametrize("fault", ["connection", "broker_start", "scale_down"])
def test_recovery_waits_for_controller_restoration_even_when_it_fails(
    monkeypatch, fault
):
    commands = []
    starts = 0
    readiness = AsyncMock()
    monkeypatch.setattr(prod, "ready", readiness)

    async def kubectl(*args):
        nonlocal starts
        commands.append(args)
        if fault == "scale_down" and args[0] == "scale" and args[-1] == "--replicas=0":
            raise RuntimeError("scale down failed")
        if args[-1] == "start_app":
            starts += 1
            if fault == "broker_start" and starts == 1:
                raise subprocess.CalledProcessError(1, "kubectl")
        return SimpleNamespace(stdout='{"items": []}')

    monkeypatch.setattr(prod, "kubectl", kubectl)
    sent = SimpleNamespace(correlation_id="recovery-request")
    monkeypatch.setattr(prod, "submit", AsyncMock(return_value=sent))
    queue = SimpleNamespace(get=AsyncMock(return_value=sent))
    delivery_channel = SimpleNamespace(
        get_queue=AsyncMock(return_value=queue), close=AsyncMock()
    )
    connection = SimpleNamespace(
        channel=AsyncMock(return_value=delivery_channel),
        ready=AsyncMock(side_effect=TimeoutError("broker reconnect timed out")),
    )
    broker_exited = []

    @asynccontextmanager
    async def broker():
        try:
            yield connection, object(), object()
        finally:
            broker_exited.append(readiness.await_count)

    monkeypatch.setattr(prod, "broker", broker)

    expected = {
        "connection": TimeoutError,
        "broker_start": subprocess.CalledProcessError,
        "scale_down": RuntimeError,
    }[fault]
    with pytest.raises(expected):
        prod.test_redelivery_survives_broker_restart_and_controller_replacement()

    scale_up = ("scale", "deployment/exaflow-controller-deployment", "--replicas=1")
    rollout = (
        "rollout",
        "status",
        "deployment/exaflow-controller-deployment",
        "--timeout=180s",
    )
    assert commands[-2:] == [scale_up, rollout]
    assert readiness.await_count == 2
    assert broker_exited == [2]
    if fault == "broker_start":
        assert starts == 2
