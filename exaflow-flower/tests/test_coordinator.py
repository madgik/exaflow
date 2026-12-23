import asyncio
import time
from datetime import datetime
from datetime import timedelta
from datetime import timezone
from pathlib import Path
from unittest.mock import AsyncMock
from unittest.mock import MagicMock
from unittest.mock import Mock
from uuid import uuid4

import pytest
from exaflower import registry
from exaflower.algorithms.utils import Manifest
from exaflower.coordinator import api
from exaflower.coordinator import cli as cli_module
from exaflower.coordinator import load_config
from exaflower.coordinator.execution import Completion
from exaflower.coordinator.execution import Execution
from exaflower.coordinator.execution import ExecutionManager
from exaflower.coordinator.execution import ExecutionRequest
from exaflower.coordinator.execution import ExecutionState
from fastapi.testclient import TestClient

COUNTS = {"a": {"training": 20}, "b": {"validation": 10}}


def request():
    return {
        "request_id": "test",
        "algorithm": {
            "name": "xgboost",
            "x": ["x"],
            "y": ["y"],
            "parameters": {"positive_class": 1},
        },
        "metadata": {
            "x": {
                "code": "x",
                "label": "X",
                "type": "continuous",
            },
            "y": {
                "code": "y",
                "label": "Y",
                "type": "binary",
                "enumerations": [
                    {"code": 0, "label": "No"},
                    {"code": 1, "label": "Yes"},
                ],
            },
        },
        "participants": {"a": ["training"], "b": ["validation"]},
        "deadline": (datetime.now(timezone.utc) + timedelta(minutes=2)).isoformat(),
    }


@pytest.fixture
def cli(monkeypatch):
    monkeypatch.setenv("FLOWER_POLL_INTERVAL", "0.02")
    monkeypatch.setenv("FLOWER_MAX_CONCURRENT_RUNS", "2")
    cli = AsyncMock()
    cli.initialize.return_value = "first"
    cli.generation = Mock(return_value="first")
    cli.status.return_value = "running"
    cli.start.return_value = "123"
    return cli


@pytest.fixture
def service(cli):
    with TestClient(
        api.create_app(load_config(), cli), client=("127.0.0.1", 3456)
    ) as client:
        client.headers["controller-id"] = str(uuid4())
        client.headers["flower-attempt"] = str(uuid4())
        yield client, cli, f"/executions/{uuid4()}"


def wait(client, path, state):
    for _ in range(100):
        status = client.get(path).json()
        if status["state"] == state:
            return status
        time.sleep(0.01)
    pytest.fail(f"Expected {state}, got {status}")


@pytest.mark.parametrize(
    "state, public, occupied",
    [
        (ExecutionState.PENDING, "pending", True),
        (ExecutionState.RUNNING, "running", True),
        (ExecutionState.SUCCEEDED, "succeeded", False),
        (ExecutionState.FAILED, "failed", False),
        (ExecutionState.CANCELLED, "cancelled", False),
        (ExecutionState.UNCONFIRMED, "failed", True),
    ],
)
def test_execution_state_controls_admission_and_result(state, public, occupied):
    record = Execution(ExecutionRequest.model_validate(request()), uuid4(), state)
    record.completion = Completion(algorithm="xgboost", counts=COUNTS, result={"x": 1})
    assert record.occupied is occupied
    assert record.status.state == public
    assert record.status.result == ({"x": 1} if public == "succeeded" else None)


def test_cancel_before_submission_releases_capacity(cli):
    record = Execution(ExecutionRequest.model_validate(request()), uuid4())
    record.cancel.set()
    asyncio.run(record.run(cli, uuid4(), load_config()))
    cli.start.assert_not_awaited()
    assert record.state is ExecutionState.CANCELLED
    assert not record.occupied


def test_duplicate_and_cancel(service):
    client, cli, path = service
    body = request()
    assert client.post(path, json=body).is_success
    assert client.get(f"/executions/{uuid4()}").status_code == 404
    assert client.post(path, json=body).is_success
    assert client.post(path, json={**body, "request_id": "other"}).status_code == 409
    client.post(path + "/cancel").raise_for_status()
    wait(client, path, "cancelled")
    cli.start.assert_awaited_once()
    cli.cancel.assert_awaited_once_with("123")


def test_completion_requires_runtime_success(service):
    client, cli, path = service
    client.post(path, json=request()).raise_for_status()
    wait(client, path, "running")
    result = {"scores": [0.2, 0.8], "details": {"label": "example", "value": None}}
    report = {"algorithm": "xgboost", "counts": COUNTS, "result": result}
    completion = path + "/completion"
    client.post(completion, json=report).raise_for_status()
    client.post(completion, json=report).raise_for_status()
    for change in (
        {"result": {"different": True}},
        {"counts": {**COUNTS, "a": {"training": 21}}},
    ):
        assert client.post(completion, json={**report, **change}).status_code == 409
    assert client.get(path).json()["result"] is None
    cli.status.return_value = "finished:completed"
    assert wait(client, path, "succeeded")["result"] == result


@pytest.mark.parametrize(
    "outcome", ["finished:failed", "finished:completed", "cli_error"]
)
def test_failed_or_unreported_execution(service, outcome):
    client, cli, path = service
    if outcome == "cli_error":
        cli.start.side_effect = RuntimeError()
    cli.status.return_value = outcome
    client.post(path, json=request()).raise_for_status()
    wait(client, path, "failed")
    cli.start.assert_awaited_once()


@pytest.mark.parametrize(
    "change",
    [
        {"metadata": {"x": request()["metadata"]["x"]}},
        {"metadata": {**request()["metadata"], "x": request()["metadata"]["y"]}},
        {"path": "/tmp/app"},
        {"participants": {"worker": ["training"]}},
        {"counts": {"a": {"training": 20}}},
    ],
)
def test_bad_request(service, change):
    client, cli, path = service
    assert client.post(path, json={**request(), **change}).status_code == 422
    cli.start.assert_not_awaited()


@pytest.mark.parametrize(
    "change",
    [
        {"name": "unknown"},
        {"name": "../other"},
    ],
)
def test_invalid_algorithm(service, change):
    client, cli, path = service
    body = request()
    body["algorithm"].update(change)
    assert client.post(path, json=body).status_code == 422
    cli.start.assert_not_awaited()


def test_ordered_schema_and_defaults():
    body = request()
    body["algorithm"]["x"] = ["age", "x"]
    body["algorithm"]["parameters"]["learning_rate"] = None
    body["metadata"]["age"] = {
        "code": "age",
        "label": "Age",
        "type": "discrete",
        "min": 0,
        "max": 120,
    }
    manifest = Manifest(
        context_id=uuid4(),
        worker_id="a",
        expires_at=body["deadline"],
        minimum_row_count=10,
        rows=COUNTS["a"],
        algorithm=body["algorithm"],
        metadata=body["metadata"],
    )
    execution = api.ExecutionRequest.model_validate(body)
    assert manifest.schema_signature() == execution.schema_signature()
    assert manifest.algorithm.parameters == {"positive_class": 1, "learning_rate": None}
    assert "counts" not in execution.model_dump()
    assert execution.algorithm.parameters == {
        "positive_class": 1,
        "num_rounds": 5,
        "local_rounds": 1,
        "learning_rate": 0.1,
        "max_depth": 6,
        "seed": 0,
    }


def test_expired_deadline(service):
    client, cli, path = service
    body = {**request(), "deadline": "2020-01-01T00:00:00Z"}
    assert client.post(path, json=body).status_code == 408
    cli.start.assert_not_awaited()


def test_reject_invalid_completion_envelope(service):
    client, cli, path = service
    client.post(path, json=request()).raise_for_status()
    wait(client, path, "running")
    report = {"algorithm": "xgboost", "counts": COUNTS, "result": {"score": 1}}
    for change in (
        {"algorithm": "other"},
        {"counts": {"a": {"training": 20}}},
        {"counts": {"a": {"validation": 20}, "b": {"training": 10}}},
        {"counts": {**COUNTS, "b": {"validation": 0}}},
        {"result": [1, 2]},
    ):
        response = client.post(path + "/completion", json={**report, **change})
        assert response.status_code == 422
    cli.status.return_value = "finished:completed"
    assert wait(client, path, "failed")["result"] is None


def test_concurrent_algorithms_keep_separate_results(service, monkeypatch):
    client, cli, path = service
    other = f"/executions/{uuid4()}"
    apps = registry.discover(Path(__file__).parent / "apps", "tests.apps")
    assert "distributed_mean" not in registry.installed()
    monkeypatch.setitem(
        registry.installed(), "distributed_mean", apps["distributed_mean"]
    )
    body = {
        **request(),
        "algorithm": {"name": "distributed_mean", "y": ["x"]},
        "metadata": {"x": request()["metadata"]["x"]},
        "participants": {"a": ["training"]},
    }
    first = client.headers["flower-attempt"]
    second = str(uuid4())
    cli.start.side_effect = ["123", "456"]
    client.post(path, json=request()).raise_for_status()
    wait(client, path, "running")
    client.headers["flower-attempt"] = second
    client.post(other, json=body).raise_for_status()
    wait(client, other, "running")
    report = {
        "algorithm": "distributed_mean",
        "counts": {"a": {"training": 20}},
        "result": {"mean": 5.0, "count": 20},
    }
    client.headers["flower-attempt"] = first
    assert client.post(path + "/completion", json=report).status_code == 422
    client.post(path + "/cancel").raise_for_status()
    assert wait(client, path, "cancelled")["result"] is None
    client.headers["flower-attempt"] = second
    client.post(other + "/completion", json=report).raise_for_status()
    cli.status.return_value = "finished:completed"
    assert wait(client, other, "succeeded")["result"] == report["result"]


def test_capacity_and_failed_stop_hold_slots(service):
    client, cli, path = service
    other = f"/executions/{uuid4()}"
    excess = f"/executions/{uuid4()}"
    first = request()
    client.post(path, json=first).raise_for_status()
    client.post(other, json=request()).raise_for_status()
    wait(client, path, "running")
    client.post(path, json=first).raise_for_status()
    response = client.post(excess, json=request())
    assert response.status_code == 429
    assert response.json()["detail"] == "flower_capacity_exceeded"
    cli.cancel.side_effect = RuntimeError()
    client.post(path + "/cancel").raise_for_status()
    wait(client, path, "failed")
    assert client.post(excess, json=request()).status_code == 429
    cli.cancel.side_effect = None
    client.post(other + "/cancel").raise_for_status()
    wait(client, other, "cancelled")
    client.post(excess, json=request()).raise_for_status()


def test_coordinator_restart_rejects_delayed_requests_for_old_attempt(cli):
    path = f"/executions/{uuid4()}"
    headers = {"controller-id": str(uuid4()), "flower-attempt": str(uuid4())}
    with TestClient(api.create_app(load_config(), cli), headers=headers) as client:
        client.post(path, json=request()).raise_for_status()
        wait(client, path, "running")

    with TestClient(
        api.create_app(load_config(), cli), headers=headers, client=("127.0.0.1", 3456)
    ) as client:
        assert cli.stop_outstanding.await_count == 2
        assert client.get(path).status_code == 404
        client.headers["flower-attempt"] = str(uuid4())
        client.post(path, json=request()).raise_for_status()
        wait(client, path, "running")
        assert client.get(path, headers=headers).status_code == 409
        assert client.post(path + "/cancel", headers=headers).status_code == 409
        report = {"algorithm": "xgboost", "counts": COUNTS, "result": {}}
        response = client.post(path + "/completion", json=report, headers=headers)
        assert response.status_code == 409
        assert client.get(path).json()["state"] == "running"


def test_retired_controller_cannot_reset_after_controller_replacement(service):
    client, cli, path = service
    old = client.headers["controller-id"]
    client.post(path, json=request()).raise_for_status()
    wait(client, path, "running")
    client.post(
        "/runtime/reset", headers={"controller-id": str(uuid4())}
    ).raise_for_status()
    assert (
        client.post("/runtime/reset", headers={"controller-id": old}).status_code == 409
    )
    assert cli.stop_outstanding.await_count == 2


def test_startup_reset_is_idempotent_and_fences_old_controller(service):
    client, cli, path = service
    old = client.headers["controller-id"]
    client.post(
        "/runtime/reset", headers={"controller-id": str(old)}
    ).raise_for_status()
    client.post(path, json=request()).raise_for_status()
    wait(client, path, "running")
    attempt = client.headers["flower-attempt"]
    new = str(uuid4())
    client.post(
        "/runtime/reset", headers={"controller-id": str(new)}
    ).raise_for_status()
    cli.cancel.assert_awaited_once()
    assert client.get(path).status_code == 409
    assert client.post(path, json=request()).status_code == 409
    client.headers["controller-id"] = new
    client.headers["flower-attempt"] = str(uuid4())
    client.post(path, json=request()).raise_for_status()
    wait(client, path, "running")
    client.post(
        "/runtime/reset", headers={"controller-id": str(new)}
    ).raise_for_status()
    assert (
        client.post("/runtime/reset", headers={"controller-id": str(old)}).status_code
        == 409
    )
    assert client.get(path).json()["state"] == "running"
    report = {"algorithm": "xgboost", "counts": COUNTS, "result": {}}
    response = client.post(
        path + "/completion", json=report, headers={"flower-attempt": attempt}
    )
    assert response.status_code == 409
    assert cli.stop_outstanding.await_count == 3


def test_failed_reset_blocks_admission(service):
    client, cli, path = service
    cli.stop_outstanding.side_effect = RuntimeError()
    assert (
        client.post(
            "/runtime/reset", headers={"controller-id": str(uuid4())}
        ).status_code
        == 503
    )
    assert client.get("/readyz").status_code == 503
    assert client.post(path, json=request()).status_code == 503
    cli.start.assert_not_awaited()


def test_superlink_replacement_blocks_new_work(service):
    client, cli, path = service
    client.post(path, json=request()).raise_for_status()
    wait(client, path, "running")
    cli.generation.return_value = "replacement"
    assert client.get(path).status_code == 410
    assert client.get("/livez").status_code == 503
    assert client.get("/readyz").status_code == 503
    assert client.post(f"/executions/{uuid4()}", json=request()).status_code == 503


@pytest.mark.parametrize("header", ["controller-id", "flower-attempt"])
def test_missing_identity_is_rejected(service, header):
    client, cli, path = service
    del client.headers[header]
    assert client.post(path, json=request()).status_code == 422
    assert client.get(path).status_code == 422
    assert client.post(path + "/cancel").status_code == 422
    if header == "flower-attempt":
        report = {"algorithm": "xgboost", "counts": COUNTS, "result": {}}
        assert client.post(path + "/completion", json=report).status_code == 422
    cli.start.assert_not_awaited()


@pytest.mark.parametrize("header", ["controller-id", "flower-attempt"])
def test_stale_identity_cannot_start_poll_or_cancel(service, header):
    client, cli, path = service
    body = request()
    client.post(path, json=body).raise_for_status()
    wait(client, path, "running")
    assert str(cli.start.await_args.args[2]) == client.headers["flower-attempt"]
    stale = {header: str(uuid4())}
    assert client.post(path, json=body, headers=stale).status_code == 409
    assert client.get(path, headers=stale).status_code == 409
    assert client.post(path + "/cancel", headers=stale).status_code == 409
    assert client.get(path).json()["state"] == "running"
    cli.start.assert_awaited_once()
    cli.cancel.assert_not_awaited()


def test_cancel_during_submission_waits_for_confirmed_stop(service):
    import threading

    client, cli, path = service
    submitted = threading.Event()
    stopping = threading.Event()
    release_start = threading.Event()
    release_stop = threading.Event()

    async def delayed_start(*args):
        submitted.set()
        while not release_start.is_set():
            await asyncio.sleep(0.01)
        return "123"

    async def delayed_stop(run_id):
        stopping.set()
        while not release_stop.is_set():
            await asyncio.sleep(0.01)

    cli.start.side_effect = delayed_start
    cli.cancel.side_effect = delayed_stop
    try:
        client.post(path, json=request()).raise_for_status()
        assert submitted.wait(2)
        assert client.post(path + "/cancel").json()["state"] == "pending"
        release_start.set()
        assert stopping.wait(2)
        assert client.get(path).json()["state"] == "running"
        report = {"algorithm": "xgboost", "counts": COUNTS, "result": {}}
        assert client.post(path + "/completion", json=report).status_code == 409
    finally:
        release_start.set()
        release_stop.set()
    wait(client, path, "cancelled")
    cli.cancel.assert_awaited_once_with("123")


def test_concurrent_resets_close_admission_and_drain_once():
    async def run():
        cli = AsyncMock()
        cli.generation = Mock(return_value="first")
        cli.initialize.return_value = "first"
        manager = ExecutionManager(load_config(), cli)
        await manager.initialize()
        draining = asyncio.Event()
        release = asyncio.Event()

        async def drain():
            draining.set()
            await release.wait()

        cli.stop_outstanding.side_effect = drain
        controller = uuid4()
        first = asyncio.create_task(manager.reset(controller))
        await asyncio.wait_for(draining.wait(), 2)
        second = asyncio.create_task(manager.reset(controller))
        await asyncio.sleep(0)
        assert not second.done()
        with pytest.raises(api.ExecutionError, match="cleanup pending"):
            manager.start(
                uuid4(),
                controller,
                uuid4(),
                api.ExecutionRequest.model_validate(request()),
            )
        release.set()
        await asyncio.gather(first, second)
        assert cli.stop_outstanding.await_count == 2
        manager.check_ready()

    asyncio.run(run())


@pytest.mark.parametrize("failure", ["create", "write", "flush", "spawn"])
def test_local_start_failure_releases_capacity(service, tmp_path, monkeypatch, failure):
    client, cli, path = service
    # Keep one of the two slots occupied throughout.
    client.post(path, json=request()).raise_for_status()
    wait(client, path, "running")
    failed = f"/executions/{uuid4()}"
    runner = cli_module.FlowerCLI(tmp_path, load_config())
    with monkeypatch.context() as patch:
        patch.setattr(cli.start, "side_effect", runner.start)
        spawn = AsyncMock(side_effect=FileNotFoundError("missing executable"))
        patch.setattr(asyncio, "create_subprocess_exec", spawn)
        if failure != "spawn":
            temporary = MagicMock()
            patch.setattr(cli_module, "NamedTemporaryFile", temporary)
            if failure == "create":
                temporary.side_effect = PermissionError()
            else:
                file = temporary.return_value.__enter__.return_value
                getattr(file, failure).side_effect = OSError("no space")
        client.post(failed, json=request()).raise_for_status()
        wait(client, failed, "failed")
        assert spawn.await_count == int(failure == "spawn")
    replacement = f"/executions/{uuid4()}"
    client.post(replacement, json=request()).raise_for_status()
    wait(client, replacement, "running")


@pytest.mark.parametrize("failure", [OSError(), {"run-id": "invalid"}])
def test_ambiguous_cli_failure_holds_capacity(service, tmp_path, failure):
    client, cli, path = service
    runner = cli_module.FlowerCLI(tmp_path, load_config())
    runner.command = AsyncMock(side_effect=[failure, failure])
    cli.start = runner.start
    for target in (path, f"/executions/{uuid4()}"):
        client.post(target, json=request()).raise_for_status()
        wait(client, target, "failed")
    assert runner.command.await_count == 2
    assert client.post(f"/executions/{uuid4()}", json=request()).status_code == 429


def test_pending_and_unconfirmed_submissions_consume_capacity(service):
    import threading

    client, cli, path = service
    release = threading.Event()

    async def delayed(*args):
        while not release.is_set():
            await asyncio.sleep(0.01)
        raise TimeoutError()

    cli.start.side_effect = delayed
    other = f"/executions/{uuid4()}"
    excess = f"/executions/{uuid4()}"
    try:
        for target in (path, other):
            client.post(target, json=request()).raise_for_status()
        assert client.get(path).json()["state"] == "pending"
        assert client.post(excess, json=request()).status_code == 429
    finally:
        release.set()
    for target in (path, other):
        wait(client, target, "failed")
    assert client.post(excess, json=request()).status_code == 429
    assert cli.start.await_count == 2
