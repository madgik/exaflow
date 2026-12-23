"""Container PID 1 ignores SIGTERM unless the worker installs a handler.

The Dockerfile exec form delivers SIGTERM to the gRPC server. The kernel
drops that signal for PID 1 when the process has no handler, so the server
has to call server.stop and leave wait_for_termination.
"""

import json
import os
import signal
import subprocess
import sys
import threading
import time
from uuid import uuid4

import pytest

_READY = "Server starting on"
_CHILD = (
    "import signal\n"
    "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
    "from exaflow.worker.grpc_server import serve\n"
    "serve()\n"
)


@pytest.mark.parametrize("interval", [None, 1, 3600])
def test_worker_process_exits_on_sigterm(tmp_path, interval):
    env = os.environ.copy()
    env.pop("EXAFLOW_WORKER_CONFIG_FILE", None)
    root = tmp_path / "flower"
    env["FLOWER_SCRATCH_ROOT"] = str(root) if interval else ""
    if interval:
        env["FLOWER_CLEANUP_INTERVAL"] = str(interval)
    env.update(
        {
            "GRPC_IP": "127.0.0.1",
            "GRPC_PORT": "0",
            "GRPC_MAX_WORKERS": "2",
            "DATA_PATH": str(tmp_path),
            "DUCKDB_PATH": str(tmp_path / "data_models.duckdb"),
            "WORKER_IDENTIFIER": "sigterm-test",
            "FEDERATION": "test",
            "LOG_LEVEL": "INFO",
            "FRAMEWORK_LOG_LEVEL": "INFO",
        }
    )
    proc = subprocess.Popen(
        [sys.executable, "-c", _CHILD],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    ready = threading.Event()
    output: list[str] = []

    def _read() -> None:
        assert proc.stdout is not None
        for line in proc.stdout:
            output.append(line)
            if _READY in line:
                ready.set()

    reader = threading.Thread(target=_read, daemon=True)
    reader.start()
    try:
        assert ready.wait(30), "worker did not start:\n" + "".join(output)
        if interval == 1:
            # Create an expired context after startup without submitting an RPC.
            folder = root / str(uuid4())
            folder.mkdir()
            manifest = {
                "context_id": folder.name,
                "expires_at": "2000-01-01T00:00:00+00:00",
            }
            (folder / "manifest.json").write_text(json.dumps(manifest))
            deadline = time.monotonic() + 5
            while folder.exists() and time.monotonic() < deadline:
                time.sleep(0.05)
            assert not folder.exists()
        proc.send_signal(signal.SIGTERM)
        try:
            code = proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)
            pytest.fail("worker stayed up after SIGTERM:\n" + "".join(output))
        assert code == 0, "".join(output)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)
