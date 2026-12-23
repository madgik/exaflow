"""Fixed local Flower application. No paths or CLI options come from a request."""

import asyncio
import json
import os
from contextlib import ExitStack
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile

from exaflower.coordinator import CoordinatorSettings

PROJECT = Path(__file__).resolve().parents[2]


class SubmissionNotAttempted(Exception):
    """No run request could have reached SuperLink."""


class FlowerCLI:
    def __init__(self, home: Path, config: CoordinatorSettings):
        self.home = home
        self.config = config
        link = config.superlink
        if link.ca_certificate:
            transport = f"root-certificates = {json.dumps(link.ca_certificate)}"
        elif link.endpoint[0] == "127.0.0.1":
            transport = "insecure = true"
        else:
            raise ValueError("Non-loopback SuperLink requires TLS")
        (home / "config.toml").write_text(
            f'[superlink.local]\naddress = "{link.address}"\n{transport}\n'
        )

    def generation(self):
        path = self.config.superlink.generation_file
        return Path(path).read_text().strip() if path else "loopback"

    async def initialize(self):
        link = self.config.superlink
        while True:
            try:
                _, writer = await asyncio.open_connection(*link.endpoint)
                writer.close()
                await writer.wait_closed()
                break
            except OSError:
                await asyncio.sleep(0.25)

        generation = self.generation()
        if not generation:
            raise RuntimeError("Missing Flower generation")
        return generation

    async def stop_outstanding(self):
        # This SuperLink is dedicated to a single Exaflow deployment.
        runs = (await self.command("ls", "local"))["runs"]
        for run in runs:
            if not run["status"].startswith("finished:"):
                await self.cancel(run["run-id"])

    async def _run_command(self, *args):
        try:
            process = await asyncio.create_subprocess_exec(
                "flwr",
                *args,
                "--format",
                "json",
                cwd=PROJECT,
                env={
                    **os.environ,
                    "FLWR_HOME": str(self.home),
                    "FLWR_DISABLE_UPDATE_CHECK": "1",
                    "FLWR_TELEMETRY_ENABLED": "0",
                },
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.DEVNULL,
            )
        except OSError as exc:
            if args[0] == "run":
                raise SubmissionNotAttempted("Could not launch Flower CLI") from exc
            raise
        try:
            stdout, _ = await asyncio.wait_for(
                process.communicate(), timeout=self.config.superlink.cli_timeout
            )
        except (TimeoutError, asyncio.CancelledError):
            if process.returncode is None:
                process.kill()
            await process.wait()
            raise
        if process.returncode:
            raise RuntimeError(f"Flower {args[0]} failed")
        return stdout

    async def command(self, *args):
        result = json.loads(await self._run_command(*args))
        if not result["success"]:
            raise RuntimeError(f"Flower {args[0]} rejected")
        return result

    @contextmanager
    def _run_config(self, context_id, request, attempt):
        with ExitStack() as stack:
            try:
                values = {
                    "context-id": str(context_id),
                    "attempt": str(attempt),
                    "algorithm": request.algorithm.name,
                    "roles": json.dumps(request.participants),
                    "completion-port": self.config.server.port,
                    "message-timeout": self.config.execution.message_timeout,
                    "parameters": json.dumps(
                        request.algorithm.parameters, allow_nan=False
                    ),
                }
                file = stack.enter_context(
                    NamedTemporaryFile(mode="w", suffix=".toml", dir=self.home)
                )
                for name, value in values.items():
                    file.write(f"{name} = {json.dumps(value, ensure_ascii=False)}\n")
                file.flush()
            except (OSError, TypeError, ValueError) as exc:
                raise SubmissionNotAttempted("Could not prepare run config") from exc
            # Errors after yielding may follow a successful submission.
            yield file.name

    async def start(self, context_id, request, attempt):
        with self._run_config(context_id, request, attempt) as config:
            result = await self.command("run", ".", "local", "--run-config", config)
        return str(int(result["run-id"]))

    async def status(self, run_id):
        result = await self.command("ls", "local", "--run-id", run_id)
        (run,) = result["runs"]
        if run["run-id"] != run_id:
            raise RuntimeError("Unexpected Flower run")
        return run["status"]

    async def cancel(self, run_id):
        try:
            await self.command("stop", run_id, "local")
        except Exception as stop_error:
            # SuperLink rejects stop if the run finished since the last poll.
            try:
                status = await self.status(run_id)
            except Exception as status_error:
                raise stop_error from status_error
            if not status.startswith("finished:"):
                raise
            return
        while not (await self.status(run_id)).startswith("finished:"):
            await asyncio.sleep(self.config.execution.poll_interval)
