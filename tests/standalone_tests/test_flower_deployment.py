import shutil
import subprocess
from unittest.mock import MagicMock
from unittest.mock import Mock

import pytest
import yaml
from invoke import Context

import tasks


@pytest.fixture
def deployment(tmp_path, monkeypatch):
    monkeypatch.setattr(tasks, "DEPLOYMENT_CONFIG_FILE", tmp_path / "deployment.toml")
    monkeypatch.setattr(
        tasks, "FLOWER_CONFIG_FILE", tmp_path / "flower" / "coordinator.toml"
    )
    monkeypatch.setattr(tasks, "WORKERS_CONFIG_DIR", tmp_path / "workers")
    monkeypatch.setattr(tasks, "CONTROLLER_CONFIG_DIR", tmp_path / "controller")
    monkeypatch.setattr(
        tasks, "CONTROLLER_WORKERS_CONFIG_FILE", tmp_path / "workers.json"
    )
    monkeypatch.setattr(tasks, "AGG_SERVER_CONFIG_DIR", tmp_path / "aggregation")
    config = tasks.toml.load(tasks.PROJECT_ROOT / ".deployment.sample.toml")
    config["flower"].update(enabled=True, scratch_root=str(tmp_path / "data"))
    config["flower"]["coordinator"].update(port=9321, message_timeout=24)
    config["flower"]["superlink"].update(port=9322, cli_timeout=21)
    return config


def generate(deployment):
    tasks.DEPLOYMENT_CONFIG_FILE.write_text(tasks.toml.dumps(deployment))
    tasks.create_configs(Context())
    return tasks.toml.load(tasks.CONTROLLER_CONFIG_DIR / "controller.toml")


@pytest.mark.parametrize("aggregation", [False, True])
def test_local_configs(deployment, aggregation, tmp_path):
    deployment["aggregation_server"]["enabled"] = aggregation
    deployment["flower"]["max_concurrent_runs"] = 3
    deployment["flower"]["cleanup_interval"] = 37
    controller = generate(deployment)
    assert controller["flower"] == {
        "enabled": True,
        "coordinator_url": "http://127.0.0.1:9321",
        "max_concurrent_runs": 3,
        "timeout": 600,
    }
    config = tasks.toml.load(tasks.FLOWER_CONFIG_FILE)
    assert config["server"] == {"host": "127.0.0.1", "port": 9321}
    assert config["execution"]["max_concurrent_runs"] == 3
    assert config["execution"]["message_timeout"] == 24
    assert config["superlink"] == {"address": "127.0.0.1:9322", "cli_timeout": 21}
    assert tasks.AGG_SERVER_CONFIG_DIR.exists() == aggregation
    for worker in deployment["workers"]:
        name = worker["id"]
        worker_flower = tasks._load_worker_config(name)["flower"]
        assert worker_flower["scratch_root"] == str(tmp_path / "data" / name)
        assert worker_flower["cleanup_interval"] == 37


@pytest.mark.parametrize("omit", [False, True])
def test_disabled_and_omitted_flower(deployment, omit):
    generate(deployment)
    if omit:
        del deployment["flower"]
    else:
        deployment["flower"]["enabled"] = False
    generate(deployment)
    assert not tasks.FLOWER_CONFIG_FILE.exists()
    with pytest.raises(ValueError, match="Enable Flower"):
        tasks.start_flower(Context())


@pytest.mark.parametrize(
    "update",
    [
        {"id": "localworker2"},
        {"id": "../escape"},
        {"supernode_port": 9321},
        {"supernode_port": 0},
        {"supernode_port": 5672},
    ],
)
def test_bad_identity_or_port_preserves_configs(deployment, update):
    generate(deployment)
    deployment["workers"][0].update(update)
    with pytest.raises(ValueError):
        generate(deployment)
    assert tasks._load_worker_config("localworker1")["identifier"] == "localworker1"


def test_shutdown_ignores_stale_pid(deployment, monkeypatch):
    generate(deployment)
    pid = tasks.FLOWER_CONFIG_FILE.with_suffix(".pid")
    pid.write_text("123")
    other = Mock(stdout="/other/.venv/bin/python -m exaflower.coordinator")
    monkeypatch.setattr(tasks.subprocess, "run", Mock(return_value=other))
    kill = Mock()
    monkeypatch.setattr(tasks.os, "killpg", kill)
    tasks.kill_flower(Context())
    kill.assert_not_called()
    assert not pid.exists()


def test_shutdown_continues_if_node_exits_before_signal(deployment, monkeypatch):
    generate(deployment)
    runtime = tasks.FLOWER_CONFIG_FILE.parent / "runtime"
    for service, pid in [("nodes/a", "123"), ("link", "124")]:
        home = runtime / service
        home.mkdir(parents=True)
        (home / "service.pid").write_text(pid)
    monkeypatch.setattr(tasks, "_flower_running", Mock(side_effect=[True, True, False]))
    kill = Mock(side_effect=[ProcessLookupError, None])
    monkeypatch.setattr(tasks.os, "killpg", kill)
    tasks.kill_flower(Context())
    assert [call.args[0] for call in kill.call_args_list] == [123, 124]
    assert not list(runtime.rglob("*.pid"))


def test_settings_changed_before_restart(deployment, monkeypatch):
    generate(deployment)
    deployment["flower"]["superlink"]["port"] = 9333
    tasks.DEPLOYMENT_CONFIG_FILE.write_text(tasks.toml.dumps(deployment))
    stop = Mock()
    monkeypatch.setattr(tasks, "kill_flower", stop)
    with pytest.raises(ValueError, match="create-configs"):
        tasks.start_flower(Context())
    stop.assert_not_called()


@pytest.mark.parametrize("coordinator_fails", [False, True])
def test_local_service_lifecycle(deployment, monkeypatch, tmp_path, coordinator_fails):
    generate(deployment)
    monkeypatch.setattr(tasks, "FLOWER_BIN", tmp_path)
    for program in ("python", "flower-superlink", "flower-supernode", "flwr"):
        (tmp_path / program).touch()
    monkeypatch.setattr(tasks.socket, "socket", MagicMock())
    monkeypatch.setattr(tasks, "_flower_ready", lambda *_: True)
    processes = [Mock(pid=i, **{"poll.return_value": None}) for i in range(10, 14)]
    if coordinator_fails:
        processes[-1].poll.return_value = 1
    spawn = Mock(side_effect=processes)
    monkeypatch.setattr(tasks.subprocess, "Popen", spawn)
    active = {process.pid for process in processes}
    stopped = []

    def stop(pid, sig):
        active.remove(pid)
        stopped.append(pid)

    monkeypatch.setattr(tasks, "_flower_running", lambda pid, service: pid in active)
    monkeypatch.setattr(tasks.os, "killpg", stop)
    if coordinator_fails:
        with pytest.raises(RuntimeError, match="coordinator startup failed"):
            tasks.start_flower(Context())
    else:
        tasks.start_flower(Context())
        assert len(list(tmp_path.rglob("*.pid"))) == 4
        # Shutdown must also find nodes removed from the deployment file.
        tasks.DEPLOYMENT_CONFIG_FILE.unlink()
        tasks.kill_flower(Context())
        assert stopped.pop(0) == 13

    assert not list(tmp_path.rglob("*.pid"))
    assert set(stopped[:2]) == {11, 12}
    assert stopped[-1] == 10
    link, first, second, coordinator = spawn.call_args_list
    assert "--disable-runtime-dependency-installation" in link.args[0]
    assert coordinator.args[0][1:] == ["-m", "exaflower.coordinator"]
    assert coordinator.kwargs["env"][tasks.FLOWER_CONFIG_ENV] == str(
        tasks.FLOWER_CONFIG_FILE
    )
    for worker, call in zip(deployment["workers"], (first, second), strict=True):
        config = tasks._load_worker_config(worker["id"])
        node_config = call.args[0][-1]
        assert f'worker-id="{worker["id"]}"' in node_config
        assert f'scratch-root="{config["flower"]["scratch_root"]}"' in node_config
        assert "127.0.0.1:9322" in call.args[0]
        assert str(worker["supernode_port"]) in call.args[0]


@pytest.mark.parametrize("enabled", [False, True])
def test_deploy_orders_and_cleans_up_services(deployment, monkeypatch, enabled):
    deployment["flower"]["enabled"] = enabled
    deployment["aggregation_server"]["enabled"] = False
    generate(deployment)
    services = Mock()
    for name in ("start_flower", "kill_flower", "start_worker", "start_controller"):
        monkeypatch.setattr(tasks, name, getattr(services, name))
    services.start_controller.side_effect = RuntimeError("failed")
    with pytest.raises(RuntimeError, match="failed"):
        tasks.deploy(Context(), install_dep=False, no_structure_data=True)
    names = [call[0] for call in services.mock_calls]
    if enabled:
        assert names == [
            "start_flower",
            "start_worker",
            "start_controller",
            "kill_flower",
        ]
    else:
        assert names == ["kill_flower", "start_worker", "start_controller"]


@pytest.mark.skipif(shutil.which("helm") is None, reason="helm is not installed")
def test_chart_uses_matching_ports_and_scratch_root():
    result = subprocess.check_output(
        [
            "helm",
            "template",
            "test",
            "kubernetes",
            "--set",
            "flower.enabled=true,flower.coordinator.port=9451",
            "--set",
            "flower.superlink.port=9452,flower.supernode_port=9453",
            "--set",
            "flower.scratch_root=/tmp/prepared,flower.coordinator.message_timeout=90",
            "--set",
            "flower.cleanup_interval=37",
            "--show-only",
            "templates/exaflow-flower.yaml",
            "--show-only",
            "templates/exaflow-controller.yaml",
            "--show-only",
            "templates/exaflow-localworker.yaml",
        ],
        text=True,
    )
    assert "http://exaflow-flower:9451" in result
    assert result.count("port: 9451") == 5
    assert "127.0.0.1:9452" in result and "exaflow-flower:9452" in result
    assert result.count("port: 9452") == 3
    assert result.count("9453") == 3
    assert result.count("/tmp/prepared") == 4
    assert result.count("name: FLOWER_CLEANUP_INTERVAL") == 1
    assert 'FLOWER_CLEANUP_INTERVAL\n          value: "37"' in result
    assert "--insecure" not in result
    assert "--enable-supernode-auth" not in result
    assert "--auth-supernode-private-key" not in result
    assert "subPathExpr: $(POD_NAME)" not in result
    assert "--root-certificates" in result
    assert "--ssl-certfile" in result
    mounted = {}
    for resource in yaml.safe_load_all(result):
        if resource["kind"] not in {"Deployment", "StatefulSet"}:
            continue
        pod = resource["spec"]["template"]["spec"]
        secrets = {
            v["name"]: v["secret"] for v in pod.get("volumes", []) if "secret" in v
        }
        for container in pod["containers"]:
            if container["name"] in {"superlink", "coordinator", "supernode"}:
                mounted[container["name"]] = [
                    secrets[m["name"]]
                    for m in container["volumeMounts"]
                    if m["name"] in secrets
                ]
    for name in ("coordinator", "supernode"):
        assert mounted[name] == [
            {
                "secretName": "exaflow-flower-tls",
                "items": [{"key": "ca.crt", "path": "ca.crt"}],
            }
        ]
    assert mounted["superlink"] == [
        {"secretName": "exaflow-flower-tls", "defaultMode": 0o440}
    ]
    assert "kind: NetworkPolicy" in result
    assert result.count("type: Recreate") == 2
    assert result.count("name: FLOWER_MAX_CONCURRENT_RUNS") == 2
    assert 'FLOWER_MESSAGE_TIMEOUT\n          value: "90"' in result
