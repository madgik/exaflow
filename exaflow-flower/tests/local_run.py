"""Run a synthetic two-worker Flower deployment on loopback."""

import asyncio
import json
import os
import signal
import socket
import subprocess
import sys
import time
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

from exaflower.coordinator import SuperLinkSettings
from exaflower.coordinator import load_config
from exaflower.coordinator.cli import FlowerCLI
from exaflower.registry import resolve

from tests.fixtures import prepare

PROJECT = Path(__file__).resolve().parents[1]


def stop(process):
    if process.poll() is None:
        os.killpg(process.pid, signal.SIGTERM)
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()


def environment(root):
    return {
        **os.environ,
        "FLWR_HOME": str(root),
        "FLWR_TELEMETRY_ENABLED": "0",
        "FLWR_DISABLE_UPDATE_CHECK": "1",
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
    }


def start(stack, root, command, *args):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    root.mkdir(parents=True, exist_ok=True)
    log = stack.enter_context((root / "service.log").open("w"))
    process = subprocess.Popen(
        [command, "--host", "127.0.0.1", "--port", str(port), *args],
        cwd=root,
        env=environment(root),
        stdout=log,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    stack.callback(stop, process)
    for _ in range(300):
        if process.poll() is not None:
            raise RuntimeError(f"{command} exited, inspect {log.name}")
        with socket.socket() as sock:
            if sock.connect_ex(("127.0.0.1", port)) == 0:
                return f"127.0.0.1:{port}"
        time.sleep(0.1)
    raise TimeoutError(command)


def run_local(tmp_path: Path):
    context_id = uuid4()
    subprocess.run(
        [
            "bash",
            str(Path(__file__).with_name("test_credentials.sh")),
            str(tmp_path),
        ],
        check=True,
    )
    ca = str(tmp_path / "tls/ca.crt")
    generation = tmp_path / "generation"
    generation.write_text("test")
    with ExitStack() as stack:
        address = start(
            stack,
            tmp_path / "link",
            "flower-superlink",
            "--disable-runtime-dependency-installation",
            "--ssl-ca-certfile",
            ca,
            "--ssl-certfile",
            str(tmp_path / "tls/tls.crt"),
            "--ssl-keyfile",
            str(tmp_path / "tls/tls.key"),
        )
        settings = load_config()
        link = SuperLinkSettings(
            address=address,
            cli_timeout=settings.superlink.cli_timeout,
            ca_certificate=ca,
            generation_file=str(generation),
        )
        cli = FlowerCLI(tmp_path, settings.model_copy(update={"superlink": link}))
        asyncio.run(cli.initialize())
        asyncio.run(cli.stop_outstanding())
        for i in [1, 2]:
            worker = f"worker{i}"
            root = tmp_path / worker
            prepare(
                root,
                context_id,
                worker,
                i * 10,
                {"training": 100 * i, "validation": 40 * i},
            )
            start(
                stack,
                root,
                "flower-supernode",
                "--root-certificates",
                ca,
                "--superlink",
                address,
                "--node-config",
                f'worker-id="{worker}" scratch-root="{root}"',
            )

        config = tmp_path / "run.toml"
        params = resolve("xgboost").with_defaults({"positive_class": 1})
        config.write_text(
            f'context-id = "{context_id}"\nalgorithm = "xgboost"\n'
            f"parameters = '{json.dumps(params)}'\n"
            """roles = '{"worker1":["training","validation"],"worker2":["training","validation"]}'\n"""
        )
        log = tmp_path / "run.log"
        with log.open("w") as stream:
            subprocess.run(
                ["flwr", "run", ".", "local", "--run-config", str(config), "--stream"],
                cwd=PROJECT,
                env=environment(tmp_path),
                stdout=stream,
                stderr=subprocess.STDOUT,
                timeout=180,
                check=True,
            )
        output = log.read_text()
        if "EXAFLOW_RESULT=" not in output:
            raise RuntimeError(f"No Flower result, inspect {log}")
        result, _ = json.JSONDecoder().raw_decode(output.split("EXAFLOW_RESULT=")[-1])
        return result


if __name__ == "__main__":
    with TemporaryDirectory() as directory:
        sys.stdout.write(json.dumps(run_local(Path(directory)), indent=2) + "\n")
