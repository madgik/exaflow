import asyncio
import tomllib
from types import SimpleNamespace
from unittest.mock import AsyncMock
from unittest.mock import Mock
from uuid import uuid4

import pytest
from exaflower.coordinator import __main__ as entrypoint
from exaflower.coordinator import load_config
from exaflower.coordinator.cli import FlowerCLI
from exaflower.coordinator.cli import SubmissionNotAttempted
from pydantic import ValidationError


@pytest.fixture(autouse=True)
def clean_config(monkeypatch):
    for name in (
        "EXAFLOW_FLOWER_COORDINATOR_CONFIG_FILE",
        "FLOWER_COORDINATOR_HOST",
        "FLOWER_COORDINATOR_PORT",
        "FLOWER_SUPERLINK",
        "FLOWER_CLI_TIMEOUT",
        "FLOWER_MAX_CONCURRENT_RUNS",
        "FLOWER_CA_CERTIFICATE",
        "FLOWER_GENERATION_FILE",
        "FLOWER_POLL_INTERVAL",
        "FLOWER_RETENTION",
        "FLOWER_MESSAGE_TIMEOUT",
    ):
        monkeypatch.delenv(name, raising=False)


def test_defaults_and_environment(monkeypatch):
    settings = load_config()
    assert settings.server.port == 8080
    assert settings.superlink.address == "127.0.0.1:8000"
    assert settings.superlink.endpoint == ("127.0.0.1", 8000)
    assert settings.superlink.cli_timeout == 30
    assert settings.execution.model_dump() == {
        "poll_interval": 5,
        "retention": 3600,
        "max_concurrent_runs": 1,
        "message_timeout": 60,
    }
    monkeypatch.setenv("FLOWER_RETENTION", "120")
    monkeypatch.setenv("FLOWER_SUPERLINK", "superlink:9000")
    configured = load_config()
    assert configured.execution.retention == 120
    assert configured.superlink.endpoint == ("superlink", 9000)
    with pytest.raises(ValidationError):
        settings.server.port = 7001


@pytest.mark.parametrize(
    "name,value",
    [
        ("FLOWER_COORDINATOR_PORT", "65536"),
        ("FLOWER_SUPERLINK", "localhost:0"),
        ("FLOWER_SUPERLINK", "missing-port"),
        ("FLOWER_POLL_INTERVAL", "nan"),
        ("FLOWER_MESSAGE_TIMEOUT", "0"),
        ("FLOWER_CLI_TIMEOUT", "-1"),
        ("FLOWER_RETENTION", "invalid"),
    ],
)
def test_invalid_config(monkeypatch, name, value):
    monkeypatch.setenv(name, value)
    with pytest.raises(ValidationError):
        load_config()


@pytest.mark.parametrize("outcome", ["completed", "stopped", "failed"])
def test_stop_rejected_after_run_finishes(tmp_path, outcome):
    cli = FlowerCLI(tmp_path, load_config())
    cli.command = AsyncMock(side_effect=RuntimeError("stop rejected"))
    cli.status = AsyncMock(return_value=f"finished:{outcome}")
    asyncio.run(cli.cancel("1"))
    cli.command.assert_awaited_once_with("stop", "1", "local")
    cli.status.assert_awaited_once_with("1")


@pytest.mark.parametrize("status", ["running", "pending", "starting", "unknown", None])
def test_failed_stop_without_terminal_status_propagates(tmp_path, status):
    cli = FlowerCLI(tmp_path, load_config())
    cli.command = AsyncMock(side_effect=RuntimeError("stop rejected"))
    cli.status = AsyncMock(return_value=status)
    if status is None:
        cli.status.side_effect = TimeoutError()
    with pytest.raises(RuntimeError, match="stop rejected"):
        asyncio.run(cli.cancel("1"))
    cli.command.assert_awaited_once_with("stop", "1", "local")
    cli.status.assert_awaited_once_with("1")


def test_server_and_run_share_settings(tmp_path, monkeypatch):
    path = tmp_path / "coordinator.toml"
    path.write_text(
        """[server]
host = "127.0.0.1"
port = 8901
[superlink]
address = "127.0.0.1:8902"
cli_timeout = 7
[execution]
poll_interval = 0.1
retention = 15
message_timeout = "${FLOWER_MESSAGE_TIMEOUT:-60}"
"""
    )
    monkeypatch.setenv("EXAFLOW_FLOWER_COORDINATOR_CONFIG_FILE", str(path))
    monkeypatch.setenv("FLOWER_MESSAGE_TIMEOUT", "27")
    config = load_config()
    run = Mock()
    monkeypatch.setattr(entrypoint.uvicorn, "run", run)
    entrypoint.main(config)
    assert run.call_args.kwargs == {
        "host": "127.0.0.1",
        "port": 8901,
        "proxy_headers": False,
    }
    cli = FlowerCLI(tmp_path, config)
    link = tomllib.loads((tmp_path / "config.toml").read_text())
    assert link["superlink"]["local"]["address"] == "127.0.0.1:8902"

    async def command(*args):
        with open(args[-1], "rb") as fp:
            values = tomllib.load(fp)
        assert values["completion-port"] == run.call_args.kwargs["port"]
        assert values["message-timeout"] == 27
        return {"run-id": 1}

    monkeypatch.setattr(cli, "command", command)
    request = SimpleNamespace(
        algorithm=SimpleNamespace(name="xgboost", parameters={}), participants={}
    )
    assert asyncio.run(cli.start(uuid4(), request, uuid4())) == "1"


def test_command_error_propagates_after_config_cleanup(tmp_path):
    cli = FlowerCLI(tmp_path, load_config())
    request = SimpleNamespace(
        algorithm=SimpleNamespace(name="x", parameters={}), participants={}
    )
    cli.command = AsyncMock(side_effect=OSError("lost response"))
    with pytest.raises(OSError, match="lost response"):
        asyncio.run(cli.start(uuid4(), request, uuid4()))
    assert list(tmp_path.iterdir()) == [tmp_path / "config.toml"]


def test_invalid_run_config_fails_before_launch(tmp_path):
    cli = FlowerCLI(tmp_path, load_config())
    cli.command = AsyncMock()
    request = SimpleNamespace(
        algorithm=SimpleNamespace(name="xgboost", parameters={"value": float("nan")}),
        participants={},
    )
    with pytest.raises(SubmissionNotAttempted):
        asyncio.run(cli.start(uuid4(), request, uuid4()))
    cli.command.assert_not_awaited()


def test_drain_accepts_run_finishing_between_list_and_stop(tmp_path):
    cli = FlowerCLI(tmp_path, load_config())
    cli.command = AsyncMock(
        side_effect=[
            {"runs": [{"run-id": "2", "status": "running"}]},
            RuntimeError("stop rejected"),
            {"runs": [{"run-id": "2", "status": "finished:completed"}]},
        ]
    )
    asyncio.run(cli.stop_outstanding())
    assert [call.args for call in cli.command.await_args_list] == [
        ("ls", "local"),
        ("stop", "2", "local"),
        ("ls", "local", "--run-id", "2"),
    ]


def test_drain_superlink_waits_for_terminal_status(tmp_path, monkeypatch):
    monkeypatch.setenv("FLOWER_POLL_INTERVAL", "0.001")
    cli = FlowerCLI(tmp_path, load_config())
    active = {"run-id": "2", "status": "running"}
    done = {"run-id": "1", "status": "finished:completed"}
    command = AsyncMock(
        side_effect=[
            {"runs": [done, active]},
            {},
            {"runs": [active]},
            {"runs": [{**active, "status": "finished:stopped"}]},
        ]
    )
    monkeypatch.setattr(cli, "command", command)
    asyncio.run(cli.stop_outstanding())
    assert [call.args for call in command.await_args_list] == [
        ("ls", "local"),
        ("stop", "2", "local"),
        ("ls", "local", "--run-id", "2"),
        ("ls", "local", "--run-id", "2"),
    ]


def test_tls_uses_only_ca_and_checks_superlink_generation(tmp_path, monkeypatch):
    ca = tmp_path / "ca.crt"
    ca.touch()
    marker = tmp_path / "generation"
    marker.write_text("first")
    monkeypatch.setenv("FLOWER_CA_CERTIFICATE", str(ca))
    monkeypatch.setenv("FLOWER_GENERATION_FILE", str(marker))
    monkeypatch.setenv("FLOWER_SUPERLINK", "superlink:9001")
    cli = FlowerCLI(tmp_path, load_config())
    settings = tomllib.loads((tmp_path / "config.toml").read_text())
    assert settings["superlink"]["local"] == {
        "address": "superlink:9001",
        "root-certificates": str(ca),
    }
    writer = Mock(wait_closed=AsyncMock())
    monkeypatch.setattr(
        asyncio, "open_connection", AsyncMock(return_value=(None, writer))
    )
    monkeypatch.setattr(cli, "command", AsyncMock())
    assert asyncio.run(cli.initialize()) == "first"
    asyncio.open_connection.assert_awaited_once_with("superlink", 9001)
    marker.write_text("replacement")
    assert asyncio.run(cli.initialize()) == "replacement"
    cli.command.assert_not_awaited()
    marker.write_text("")
    with pytest.raises(RuntimeError, match="generation"):
        asyncio.run(cli.initialize())


def test_no_insecure_remote_link(tmp_path, monkeypatch):
    monkeypatch.setenv("FLOWER_SUPERLINK", "exaflow-flower:8000")
    with pytest.raises(ValueError, match="requires TLS"):
        FlowerCLI(tmp_path, load_config())
