"""
Deployment script used for the development of the Exaflow.

In order to understand this script a basic knowledge of the system is required, this script
does not contain the documentation of the engine. The documentation in this script
is targeted to the specifics of the development deployment process.

This script deploys all the containers and api natively on your machine.
It deploys the containers on different ports and then configures the api to use the appropriate ports.

A worker service uses a configuration file either on the default location './exaflow/worker/config.toml'
or in the location of the env variable 'EXAFLOW_WORKER_CONFIG_FILE', if the env variable is set.
This deployment script used for development, uses the env variable logic, therefore before deploying each
worker service the env variable is changed to the location of the worker api' config file.

In order for this script to work the './configs/workers' folder should contain all the worker's config files
following the './exaflow/worker/config.toml' as template.
You can either create the files manually or using a '.deployment.toml' file with the following template
```
ip = "172.17.0.1"
log_level = "INFO"
framework_log_level ="INFO"

[controller]
port = 5100

[[workers]]
id = "localworker1"
grpc_port=5671

[[workers]]
id = "localworker2"
grpc_port=5672
```

and by running the command 'inv create-configs'.

The worker api are named after their config file. If a config file is named './configs/workers/localworker1.toml'
the worker service will be called 'localworker1' and should be referenced using that in the following commands.

Paths are subject to change so in the following documentation the global variables will be used.

"""

import copy
import json
import os
import re
import shlex
import shutil
import signal
import socket
import stat
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from contextlib import contextmanager
from enum import Enum
from itertools import cycle
from os import listdir
from os import path
from pathlib import Path
from textwrap import indent
from time import sleep

import requests
import toml
from invoke import UnexpectedExit
from invoke import task
from termcolor import colored

PROJECT_ROOT = Path(__file__).parent
DEPLOYMENT_CONFIG_FILE = PROJECT_ROOT / ".deployment.toml"
WORKERS_CONFIG_DIR = PROJECT_ROOT / "configs" / "workers"
WORKER_CONFIG_TEMPLATE_FILE = PROJECT_ROOT / "exaflow" / "worker" / "config.toml"
CONTROLLER_CONFIG_DIR = PROJECT_ROOT / "configs" / "controller"
AGG_SERVER_CONFIG_DIR = PROJECT_ROOT / "configs" / "aggregation_server"
CONTROLLER_WORKERS_CONFIG_FILE = (
    PROJECT_ROOT / "configs" / "controller" / "workers_config.json"
)
CONTROLLER_CONFIG_TEMPLATE_FILE = (
    PROJECT_ROOT / "exaflow" / "controller" / "config.toml"
)
FLOWER_DIR = PROJECT_ROOT / "exaflow-flower"
FLOWER_BIN = FLOWER_DIR / ".venv/bin"
FLOWER_CONFIG_FILE = PROJECT_ROOT / "configs" / "flower" / "coordinator.toml"
FLOWER_CONFIG_TEMPLATE = FLOWER_DIR / "exaflower" / "coordinator" / "config.toml"
FLOWER_CONFIG_ENV = "EXAFLOW_FLOWER_COORDINATOR_CONFIG_FILE"
AGG_SERVER_DIR = PROJECT_ROOT / "exaflow" / "aggregation_server"
AGG_SERVER_CONFIG_TEMPLATE_FILE = AGG_SERVER_DIR / "config.toml"


def _ensure_directory(path: Path) -> None:
    """Create a shared directory. Several processes import tasks at once."""
    path.mkdir(parents=True, exist_ok=True)


OUTDIR = Path("/tmp/exaflow/")
CLEANUP_DIR = Path("/tmp/cleanup_entries/")
_ensure_directory(OUTDIR)
_ensure_directory(CLEANUP_DIR)

TEST_DATA_FOLDER = PROJECT_ROOT / "tests" / "test_data"

EXAREME3_ALGORITHM_FOLDERS_ENV_VARIABLE = "EXAREME3_ALGORITHM_FOLDERS"
FLOWER_ALGORITHM_FOLDERS_ENV_VARIABLE = "FLOWER_ALGORITHM_FOLDERS"
EXAFLOW_WORKER_CONFIG_FILE = "EXAFLOW_WORKER_CONFIG_FILE"
EXAFLOW_CONTROLLER_CONFIG_FILE = "EXAFLOW_CONTROLLER_CONFIG_FILE"
EXAFLOW_AGG_SERVER_CONFIG_FILE = "EXAFLOW_AGG_SERVER_CONFIG_FILE"
DATA_PATH = "DATA_PATH"
WORKER_STARTUP_SUCCESS_LOG = "Data folder loaded successfully on startup."
WORKER_STARTUP_TIMEOUT_SECONDS = 120
# Reserve worker gRPC threads for metadata and health calls.
# Keep in sync with the Helm worker templates.
WORKER_GRPC_SPARE_THREADS = 4
UV_RUN_NO_SYNC = "uv run --no-sync"
# kill-controller sends SIGTERM so Uvicorn runs its shutdown hooks, then
# SIGKILL to processes still alive after the timeout. The default covers the
# drain plus the bounded cancel, cleanup, and shutdown hooks (GRACEFUL_TIMEOUT +
# SHUTDOWN_RPC_CANCEL_TIMEOUT + SHUTDOWN_CLEANUP_TIMEOUT + SHUTDOWN_TIMEOUT in
# exaflow/controller/services/controller_shutdown.py). This file must not load the
# exaflow package, which takes seconds, so test_kill_controller.py keeps the sum
# equal.
# An idle process still returns as soon as it exits. CONTROLLER_STOP_TIMEOUT or
# --stop-timeout overrides it.
CONTROLLER_TERMINATE_TIMEOUT_SECONDS = 195
# Uvicorn settings, equal to exaflow/controller/http/server_config.py (kept
# equal by test_kill_controller.py for the same reason).
CONTROLLER_UVICORN_WORKERS = 1
CONTROLLER_GRACEFUL_TIMEOUT_SECONDS = 120
CONTROLLER_LOG_CONFIG = PROJECT_ROOT / "exaflow/controller/http/log_config.json"
# inv start-controller and inv cleanup stop the controller as a side effect, so
# they do not wait out the drain of a running analysis.
CONTROLLER_RESTART_TIMEOUT_SECONDS = 10
CONTROLLER_TERMINATE_POLL_INTERVAL_SECONDS = 0.5


def _controller_stop_timeout(stop_timeout, default: float) -> float:
    if stop_timeout is not None and stop_timeout != "":
        return float(stop_timeout)
    raw = os.environ.get("CONTROLLER_STOP_TIMEOUT")
    if raw:
        return float(raw)
    return default


def _expand_path(path_value) -> Path:
    """Expand environment variables and user symbols inside *path_value*."""

    return Path(os.path.expanduser(os.path.expandvars(str(path_value))))


def _load_worker_config(worker_id: str) -> dict | None:
    config_path = WORKERS_CONFIG_DIR / f"{worker_id}.toml"
    if not config_path.exists():
        return None
    with open(config_path) as fp:
        return toml.load(fp)


def _worker_data_path(worker_id: str) -> Path:
    return TEST_DATA_FOLDER / ".data_paths" / worker_id


# TODO Replace invoke's lack of pre-task support when implemented https://github.com/pyinvoke/invoke/issues/170
# Right now if we call a task from another task, the "pre"-task is not executed


def _local_flower_config(deployment):
    """Build matching loopback addresses and worker-specific node arguments."""
    flower = deployment["flower"]
    config = toml.load(FLOWER_CONFIG_TEMPLATE)
    coordinator = flower.get("coordinator", {}).copy()
    port = coordinator.pop("port", 8080)
    config["server"].update(host="127.0.0.1", port=port)
    config["execution"].update(coordinator)
    if "max_concurrent_runs" in flower:
        config["execution"]["max_concurrent_runs"] = flower["max_concurrent_runs"]
    link = flower.get("superlink", {}).copy()
    link_port = link.pop("port", 8000)
    config["superlink"].update(link, address=f"127.0.0.1:{link_port}")
    config["superlink"].pop("ca_certificate")
    config["superlink"].pop("generation_file")

    root = _expand_path(flower.get("scratch_root", ".stored_data/flower"))
    root = (PROJECT_ROOT / root).resolve()
    nodes = {}
    ports = [deployment.get("controller", {}).get("port", 5000), port, link_port]
    if deployment["aggregation_server"]["enabled"]:
        ports.append(deployment["aggregation_server"]["port"])
    for index, worker in enumerate(deployment["workers"]):
        name = worker["id"]
        if not re.fullmatch(r"[A-Za-z0-9_-][A-Za-z0-9_.-]*", name) or name in nodes:
            raise ValueError(f"Invalid or duplicate Flower worker ID: {name!r}")
        port = worker.get("supernode_port", 8001 + index)
        ports.extend([worker["grpc_port"], port])
        nodes[name] = (port, str(root / name))
    if not nodes:
        raise ValueError("Flower requires at least one worker")
    if any(type(port) is not int or not 1 <= port <= 65535 for port in ports):
        raise ValueError("Local service ports must be integers between 1 and 65535")
    if len(ports) != len(set(ports)):
        raise ValueError("Local service ports must be unique")
    return config, nodes


@task
def create_configs(c):
    """Generate local service configurations from .deployment.toml."""
    if not Path(DEPLOYMENT_CONFIG_FILE).is_file():
        raise FileNotFoundError(
            f"Deployment config file '{DEPLOYMENT_CONFIG_FILE}' not found."
        )

    deployment_config = toml.load(DEPLOYMENT_CONFIG_FILE)
    flower = deployment_config.get("flower", {})
    nodes = {}
    if flower.get("enabled"):
        coordinator, nodes = _local_flower_config(deployment_config)
    if WORKERS_CONFIG_DIR.is_dir():
        shutil.rmtree(WORKERS_CONFIG_DIR)
    WORKERS_CONFIG_DIR.mkdir(parents=True)

    with open(WORKER_CONFIG_TEMPLATE_FILE) as fp:
        template_worker_config = toml.load(fp)

    max_concurrent_experiments = deployment_config["max_concurrent_experiments"]
    num_workers = len(deployment_config["workers"])

    for worker in deployment_config["workers"]:
        worker_config = copy.deepcopy(template_worker_config)

        aggregation_enabled = deployment_config["aggregation_server"]["enabled"]
        aggregation_dns = ""
        if aggregation_enabled:
            aggregation_dns = f"{deployment_config['ip']}:{deployment_config['aggregation_server']['port']}"

        worker_config["identifier"] = worker["id"]
        if nodes:
            worker_config["flower"]["scratch_root"] = nodes[worker["id"]][1]
            if "cleanup_interval" in flower:
                worker_config["flower"]["cleanup_interval"] = flower["cleanup_interval"]
        elif flower:
            worker_config["flower"]["scratch_root"] = ""
        worker_config["federation"] = deployment_config["federation"]
        worker_config["log_level"] = deployment_config["log_level"]
        worker_config["framework_log_level"] = deployment_config["framework_log_level"]
        worker_config["aggregation_server"]["enabled"] = aggregation_enabled
        worker_config["aggregation_server"]["dns"] = aggregation_dns

        worker_config["grpc"]["ip"] = deployment_config["ip"]
        worker_config["grpc"]["port"] = worker["grpc_port"]
        worker_config["grpc"]["bind_ip"] = "0.0.0.0"
        # Every concurrent analysis holds a worker thread for its RunUdf call,
        # which can block on aggregation until the other workers join.
        worker_config["grpc"]["max_workers"] = (
            max_concurrent_experiments + WORKER_GRPC_SPARE_THREADS
        )

        worker_config["worker_tasks"]["tasks_timeout"] = deployment_config[
            "worker_tasks_timeout"
        ]

        worker_config["privacy"]["minimum_row_count"] = deployment_config["privacy"][
            "minimum_row_count"
        ]
        worker_config["privacy"]["protect_local_data"] = deployment_config["privacy"][
            "protect_local_data"
        ]

        worker_config["duckdb"] = {
            "path": f"{str(_worker_data_path(worker_config['identifier']))}/data_models.duckdb"
        }

        worker_config_file = WORKERS_CONFIG_DIR / f"{worker['id']}.toml"
        with open(worker_config_file, "w+") as fp:
            toml.dump(worker_config, fp)

    # Create the controller config file
    with open(CONTROLLER_CONFIG_TEMPLATE_FILE) as fp:
        template_controller_config = toml.load(fp)
    controller_config = copy.deepcopy(template_controller_config)
    controller_config["node_identifier"] = "controller"
    controller_config["federation"] = deployment_config["federation"]
    controller_config["log_level"] = deployment_config["log_level"]
    controller_config["framework_log_level"] = deployment_config["framework_log_level"]

    controller_config["worker_landscape_aggregator_update_interval"] = (
        deployment_config["worker_landscape_aggregator_update_interval"]
    )
    aggregation_enabled = deployment_config["aggregation_server"]["enabled"]
    controller_config["aggregation_server"]["enabled"] = aggregation_enabled
    controller_config["aggregation_server"]["dns"] = (
        f"{deployment_config['ip']}:{deployment_config['aggregation_server']['port']}"
        if aggregation_enabled
        else ""
    )
    controller_config["worker_tasks_timeout"] = deployment_config[
        "worker_tasks_timeout"
    ]
    controller_config["max_concurrent_experiments"] = max_concurrent_experiments

    # Preserve the template's defaults and defer URL interpolation to the
    # controller loader. Invoke tasks must not import the Exaflow runtime.
    controller_config["rabbitmq"].update(deployment_config.get("rabbitmq", {}))
    for key in controller_config["flower"]:
        if key in flower:
            controller_config["flower"][key] = flower[key]
    if nodes:
        port = coordinator["server"]["port"]
        controller_config["flower"]["coordinator_url"] = f"http://127.0.0.1:{port}"
        FLOWER_CONFIG_FILE.parent.mkdir(parents=True, exist_ok=True)
        with FLOWER_CONFIG_FILE.open("w") as fp:
            toml.dump(coordinator, fp)
    else:
        FLOWER_CONFIG_FILE.unlink(missing_ok=True)

    controller_config["deployment_type"] = "LOCAL"

    controller_config["workers"]["config_file"] = str(CONTROLLER_WORKERS_CONFIG_FILE)
    controller_config["workers"]["dns"] = ""
    controller_config["workers"]["port"] = ""

    CONTROLLER_CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    controller_config_file = CONTROLLER_CONFIG_DIR / "controller.toml"
    with open(controller_config_file, "w+") as fp:
        toml.dump(controller_config, fp)

    # Create the controller workers config file
    workers_addresses = [
        f"{deployment_config['ip']}:{worker['grpc_port']}"
        for worker in deployment_config["workers"]
    ]
    with open(CONTROLLER_WORKERS_CONFIG_FILE, "w+") as fp:
        json.dump(workers_addresses, fp)

    # Create the aggregation_server config file
    if not deployment_config["aggregation_server"]["enabled"]:
        return
    with open(AGG_SERVER_CONFIG_TEMPLATE_FILE) as fp:
        template_aggregation_server_config = toml.load(fp)
    aggregation_server_config = copy.deepcopy(template_aggregation_server_config)
    aggregation_server_config["enabled"] = deployment_config["aggregation_server"][
        "enabled"
    ]
    aggregation_server_config["port"] = deployment_config["aggregation_server"]["port"]
    # Each Aggregate call holds a thread while it waits for the other workers,
    # so every concurrent analysis needs one per worker, as in Helm.
    aggregation_server_config["max_grpc_connections"] = (
        max_concurrent_experiments * num_workers
    )
    aggregation_server_config["max_wait_for_aggregation_inputs"] = deployment_config[
        "aggregation_server"
    ]["max_wait_for_aggregation_inputs"]
    aggregation_server_config["log_level"] = deployment_config["log_level"]

    AGG_SERVER_CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    aggregation_server_config_file = AGG_SERVER_CONFIG_DIR / "aggregation_server.toml"
    with open(aggregation_server_config_file, "w+") as fp:
        toml.dump(aggregation_server_config, fp)


@task
def install_dependencies(c):
    """Install project dependencies using uv."""
    message("Installing dependencies...", Level.HEADER)
    cmd = "uv sync --all-groups"
    run(c, cmd)


@task(iterable=["worker"], name="create-duckdb")
def create_duckdb(c, worker):
    """Prepare DuckDB files for the specified workers."""

    if not worker:
        message("Please specify a worker using --worker <worker>", Level.WARNING)
        sys.exit(1)

    for worker_id in worker:
        duckdb_path = _worker_data_path(worker_id)
        clean_duckdb(duckdb_path)
        message(
            f"Reset DuckDB file for worker: {worker_id} at {duckdb_path}.",
            Level.HEADER,
        )


@task
def update_wla(c):
    url = f"http://localhost:{get_controller_port()}/wla"
    try:
        response = requests.post(url, timeout=10)
    except requests.RequestException as exc:
        message(
            f"Warning: failed to update wla ({exc}); controller may still be starting.",
            Level.WARNING,
        )
        return

    if response.status_code != 200:
        raise Exception("Failed to update the wla")
    print("Successfully updated wla.")


def _structure_data(worker=None):
    """
    Delegate dataset structuring to worker_data_paths_builder.py and
    reprint its output using our message() logging system.
    """

    def get_worker_configs():
        config_files = [
            WORKERS_CONFIG_DIR / file for file in listdir(WORKERS_CONFIG_DIR)
        ]
        if not config_files:
            raise RuntimeError(f"No worker configs in: {WORKERS_CONFIG_DIR}")

        configs = []
        for cfg in config_files:
            with open(cfg) as fp:
                configs.append(toml.load(fp))
        return configs

    def filter_worker_configs(worker_configs, worker_identifier):
        return [
            config["identifier"]
            for config in worker_configs
            if (not worker_identifier or config["identifier"] == worker_identifier)
        ]

    worker_configs = get_worker_configs()

    worker_ids = sorted(filter_worker_configs(worker_configs, worker))
    if not worker_ids:
        raise Exception("No workers found.")

    script_path = Path(__file__).parent / "tests" / "worker_data_paths_builder.py"

    cmd = [
        sys.executable,
        str(script_path),
        "--workers",
        *worker_ids,
    ]

    # Run helper script and capture its output
    result = subprocess.run(cmd, capture_output=True, text=True)

    # Reprint script output inside Removing directoryyour message() logger
    if result.stdout.strip():
        message(result.stdout.strip(), Level.HEADER)

    if result.stderr.strip():
        message(result.stderr.strip(), Level.ERROR)

    # Raise if failed
    if result.returncode != 0:
        raise subprocess.CalledProcessError(
            result.returncode, cmd, result.stdout, result.stderr
        )


@task(iterable=["port"])
def structure_data(c, worker=None):
    _structure_data(worker)


@task
def kill_worker(c, worker=None, all_=False, silence=False):
    """
    Kill the worker(s) service(s).

    :param worker: The worker service to kill.
    :param all_: If set, all worker api will be killed.
    """

    if all_:
        worker_pattern = ""
    elif worker:
        worker_pattern = worker
    else:
        message(
            "Please specify a worker using --worker <worker> or use --all",
            Level.WARNING,
        )
        sys.exit(1)

    process_pattern = "python -m exaflow.worker.grpc_server"
    grep_cmd = f"ps aux | grep '[p]ython -m exaflow.worker.grpc_server' | grep '{worker_pattern}' "
    res_bin = run(c, grep_cmd, warn=True, show_ok=False)

    if res_bin.ok:
        if not silence:
            message(
                f"Killing previous worker gRPC instance(s) with pattern '{worker_pattern}' ...",
                Level.HEADER,
            )
        cmd = (
            f"pids=$(ps aux | grep '[p]ython -m exaflow.worker.grpc_server' | grep '{worker_pattern}' | awk '{{print $2}}') "
            '&& if [ -n "$pids" ]; then kill -9 $pids; fi'
        )
        run(c, cmd, warn=True, show_ok=False)
    else:
        if not silence:
            message("No worker instances found", Level.HEADER)


def validate_algorithm_folders(folders, name):
    """Validates and retrieves the algorithm folder configuration."""
    if not folders:
        folders = get_deployment_config(name)
    if not isinstance(folders, str):
        raise ValueError(f"The {name} configuration must be a comma-separated string.")
    return folders


@contextmanager
def env_prefixes(c, env_vars):
    """
    A context manager that applies a set of environment variable prefixes
    using an ExitStack.
    """
    with ExitStack() as stack:
        for key, value in env_vars.items():
            stack.enter_context(c.prefix(f"export {key}={shlex.quote(str(value))}"))
        yield


def _wait_for_worker_startup(worker_id: str, log_path: Path):
    """Block until the worker log contains the startup success message."""
    deadline = time.monotonic() + WORKER_STARTUP_TIMEOUT_SECONDS
    while time.monotonic() < deadline:
        if log_path.exists():
            try:
                with log_path.open() as fp:
                    log_contents = fp.read()
            except OSError as exc:
                message(
                    f"Could not read log file for worker {worker_id}: {exc}",
                    Level.WARNING,
                )
            else:
                if WORKER_STARTUP_SUCCESS_LOG in log_contents:
                    message(f"Worker {worker_id} ready.", Level.SUCCESS)
                    return
        sleep(1)
    raise TimeoutError(
        f"Worker {worker_id} did not log '{WORKER_STARTUP_SUCCESS_LOG}' within "
        f"{WORKER_STARTUP_TIMEOUT_SECONDS} seconds. Check logs at {log_path}."
    )


@task
def start_worker(
    c,
    worker=None,
    all_=False,
    framework_log_level=None,
    detached=False,
    exareme3_algorithm_folders=None,
):
    """
    (Re)Start the worker(s) service(s). If a worker service is running, stop and start it again.

    :param worker: The worker to start, using the proper file in the `WORKERS_CONFIG_DIR`.
    :param all_: If set, the workers of which the configuration file exists, will be started.
    :param framework_log_level: If not provided, it will look into the `DEPLOYMENT_CONFIG_FILE`.
    :param detached: If set to True, it will start the service in the background.

    The containers related to the api remain unchanged.
    """

    if not framework_log_level:
        framework_log_level = get_deployment_config("framework_log_level")

    # Validate algorithm folders
    exareme3_algorithm_folders = validate_algorithm_folders(
        exareme3_algorithm_folders, "exareme3_algorithm_folders"
    )

    worker_ids = sorted(get_worker_ids(all_, worker))

    # If we're not detached and not starting all, keep the old sequential / attached behavior
    if len(worker_ids) == 1 and not detached and not all_:
        worker_id = worker_ids[0]
        kill_worker(c, worker_id)
        message(f"Starting Worker {worker_id}...", Level.HEADER)
        worker_config_file = WORKERS_CONFIG_DIR / f"{worker_id}.toml"

        env_vars = {
            EXAREME3_ALGORITHM_FOLDERS_ENV_VARIABLE: exareme3_algorithm_folders,
            EXAFLOW_WORKER_CONFIG_FILE: worker_config_file,
            DATA_PATH: (_worker_data_path(worker_id)).as_posix(),
        }

        with env_prefixes(c, env_vars):
            cmd = (
                f"PYTHONPATH={PROJECT_ROOT} {UV_RUN_NO_SYNC} python -m "
                f"exaflow.worker.grpc_server --worker-id {worker_id}"
            )
            run(c, cmd, attach_=True)
        return  # we're done

    # ------------------------------------------------------------------
    # Parallel branch: detached / all_ (background workers)
    # ------------------------------------------------------------------

    def _restart_single_worker(worker_id: str):
        """Kill and start a single worker (background)."""
        kill_worker(c, worker_id, silence=True)

        worker_config_file = WORKERS_CONFIG_DIR / f"{worker_id}.toml"
        env_vars = {
            EXAREME3_ALGORITHM_FOLDERS_ENV_VARIABLE: exareme3_algorithm_folders,
            EXAFLOW_WORKER_CONFIG_FILE: worker_config_file,
            DATA_PATH: (_worker_data_path(worker_id)).as_posix(),
        }

        with env_prefixes(c, env_vars):
            outpath = OUTDIR / f"{worker_id}.out"
            cmd = (
                f"PYTHONPATH={PROJECT_ROOT}: {UV_RUN_NO_SYNC} python -m "
                f"exaflow.worker.grpc_server --worker-id {worker_id} "
                f"> {outpath} 2>&1"
            )
            run(c, cmd, wait=False)
        _wait_for_worker_startup(worker_id, outpath)

    message(f"Starting Workers {worker_ids}...", Level.HEADER)
    # Use as many threads as workers (you can cap this if you like)
    max_workers = max(1, len(worker_ids))
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        # Submit all workers in parallel
        futures = [executor.submit(_restart_single_worker, wid) for wid in worker_ids]
        # Block until every worker logs the expected startup message
        for future in futures:
            future.result()


@task
def kill_aggregation_server(c):
    """
    Kill any running exaflow.aggregation_server.server processes.
    """
    res = c.run(
        "ps aux | grep '[e]xaflow.aggregation_server.server'", warn=True, hide="both"
    )
    if res.ok and res.stdout.strip():
        message("Killing existing aggregation_server ...", Level.HEADER)
        c.run(
            "ps aux | grep '[e]xaflow.aggregation_server.server' "
            "| awk '{print $2}' | xargs kill -9",
            warn=True,
        )
        message("Ok", Level.SUCCESS)
    else:
        message("No aggregation_server process found.", Level.HEADER)


@task(pre=[kill_aggregation_server])
def start_aggregation_server(c, detached: bool = False):
    """Start the aggregation_server gRPC service."""
    kill_aggregation_server(c)
    message("Starting aggregation server...", Level.HEADER)

    config_file = AGG_SERVER_CONFIG_DIR / "aggregation_server.toml"
    if not config_file.exists():
        config_file = AGG_SERVER_CONFIG_TEMPLATE_FILE
    if not config_file.exists():
        message(f"Config not found: {config_file}", Level.ERROR)
        return

    env = os.environ.copy()
    env["AGG_SERVER_CONFIG_FILE"] = str(config_file)

    # run the script directly instead of -m exaflow.aggregation_server.server
    run_cmd = (
        f"cd {PROJECT_ROOT!s} && {UV_RUN_NO_SYNC} python -m "
        "exaflow.aggregation_server.server"
    )

    if detached:
        logf = OUTDIR / "aggregation_server.out"
        c.run(
            f"{run_cmd} >> {logf!s} 2>&1 &",
            env=env,
            pty=False,
            disown=True,
            warn=True,
        )
        message("Ok.", Level.SUCCESS)
    else:
        c.run(run_cmd, env=env, pty=True)


def _pid_alive(pid: str) -> bool:
    try:
        os.kill(int(pid), 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _pids_still_alive(pid_list: list[str]) -> list[str]:
    return [pid for pid in pid_list if _pid_alive(pid)]


def _terminate_pids(c, pids: str, timeout: float | None = None) -> None:
    """Send SIGTERM to pids, then SIGKILL the ones alive after the timeout."""
    pid_list = pids.split()
    limit = CONTROLLER_TERMINATE_TIMEOUT_SECONDS if timeout is None else timeout
    # Polite request to terminate: runs the shutdown hooks.
    # spin=False: the invoke spinner sleeps before every command, which would
    # stretch the grace period.
    run(c, f"kill {pids}", warn=True, show_ok=False, spin=False)
    deadline = time.monotonic() + limit
    while time.monotonic() < deadline:
        if not _pids_still_alive(pid_list):
            return
        sleep(CONTROLLER_TERMINATE_POLL_INTERVAL_SECONDS)
    # The last poll can be a sleep old. A pid that exited in that window
    # must not be SIGKILLed.
    alive = _pids_still_alive(pid_list)
    if alive:
        run(c, f"kill -9 {' '.join(alive)}", warn=True, show_ok=False, spin=False)


def _kill_controller(c, timeout: float) -> None:
    controller_port = get_controller_port()
    lsof_res = run(
        c,
        f"lsof +c 0 -nP -iTCP:{controller_port} -sTCP:LISTEN",
        warn=True,
        show_ok=False,
    )
    pids_to_kill = set()
    non_controller_listeners = []
    if lsof_res.ok and lsof_res.stdout.strip():
        for line in lsof_res.stdout.strip().splitlines()[1:]:
            parts = line.split()
            if len(parts) < 2:
                continue
            command = parts[0].lower()
            pid = parts[1]
            # lsof's default command field is 9 characters, so python3.11 is
            # python3.1. +c 0 asks for the full name; the prefix match covers
            # a truncated name if that flag is ignored.
            if command == "uvicorn" or command.startswith("python"):
                pids_to_kill.add(pid)
            else:
                non_controller_listeners.append((parts[0], pid))

    if pids_to_kill:
        message("Stopping previous Uvicorn instances...", Level.HEADER)
        pids = " ".join(sorted(pids_to_kill))
        _terminate_pids(c, pids, timeout=timeout)
        return

    # Fallback for controllers that may not expose a listening socket yet.
    uvicorn_process_patterns = (
        "uvicorn exaflow.controller.http.app:app",
        "exaflow.controller.http.app:app",
    )
    for process_pattern in uvicorn_process_patterns:
        res = run(c, f"pgrep -f '{process_pattern}'", warn=True, show_ok=False)
        if res.ok and res.stdout.strip():
            pids = " ".join(res.stdout.strip().splitlines())
            message("Stopping previous Uvicorn instances...", Level.HEADER)
            _terminate_pids(c, pids, timeout=timeout)
            return

    if non_controller_listeners:
        listeners = ", ".join(
            f"{command}(pid={pid})" for command, pid in non_controller_listeners
        )
        message(
            f"No controller process found. Port {controller_port} is used by: {listeners}",
            Level.WARNING,
        )
        return

    message("No uvicorn instance found", Level.HEADER)


@task
def kill_controller(c, stop_timeout=None):
    """Stop the controller. ``stop_timeout`` is seconds before SIGKILL.

    The default waits out Uvicorn's drain and shutdown hooks. Pass
    ``--stop-timeout`` or set ``CONTROLLER_STOP_TIMEOUT`` to cut that short.
    """
    _kill_controller(
        c,
        _controller_stop_timeout(stop_timeout, CONTROLLER_TERMINATE_TIMEOUT_SECONDS),
    )


@task
def start_controller(
    c,
    detached=False,
    exareme3_algorithm_folders=None,
    flower_algorithm_folders=None,
):
    """
    (Re)Start the controller service. If the service is already running, stop and start it again.
    """

    # Validate algorithm folders
    exareme3_algorithm_folders = validate_algorithm_folders(
        exareme3_algorithm_folders, "exareme3_algorithm_folders"
    )
    flower_algorithm_folders = flower_algorithm_folders or os.getenv(
        FLOWER_ALGORITHM_FOLDERS_ENV_VARIABLE
    )
    if not flower_algorithm_folders and DEPLOYMENT_CONFIG_FILE.is_file():
        flower_algorithm_folders = toml.load(DEPLOYMENT_CONFIG_FILE).get(
            "flower_algorithm_folders"
        )
    if flower_algorithm_folders is not None:
        flower_algorithm_folders = validate_algorithm_folders(
            flower_algorithm_folders, "flower_algorithm_folders"
        )

    _kill_controller(
        c, _controller_stop_timeout(None, CONTROLLER_RESTART_TIMEOUT_SECONDS)
    )
    message("Starting Controller...", Level.HEADER)
    controller_config_file = CONTROLLER_CONFIG_DIR / "controller.toml"
    controller_port = get_controller_port()

    # Build a dictionary of environment variables for the controller
    env_vars = {
        EXAREME3_ALGORITHM_FOLDERS_ENV_VARIABLE: exareme3_algorithm_folders,
        EXAFLOW_CONTROLLER_CONFIG_FILE: controller_config_file,
    }
    if flower_algorithm_folders:
        env_vars[FLOWER_ALGORITHM_FOLDERS_ENV_VARIABLE] = flower_algorithm_folders

    # Use the helper context manager to apply environment variable prefixes
    with env_prefixes(c, env_vars):
        outpath = OUTDIR / "controller.out"
        if detached:
            cmd = (
                f"PYTHONPATH={PROJECT_ROOT} {UV_RUN_NO_SYNC} uvicorn "
                "exaflow.controller.http.app:app "
                f"--host 0.0.0.0 --port {controller_port} "
                f"--workers {CONTROLLER_UVICORN_WORKERS} "
                f"--timeout-graceful-shutdown {CONTROLLER_GRACEFUL_TIMEOUT_SECONDS} "
                f"--log-config {CONTROLLER_LOG_CONFIG} "
                f">> {outpath} 2>&1"
            )
            run(c, cmd, wait=False)
        else:
            cmd = (
                f"PYTHONPATH={PROJECT_ROOT} {UV_RUN_NO_SYNC} uvicorn "
                "exaflow.controller.http.app:app "
                f"--host 0.0.0.0 --port {controller_port} "
                f"--workers {CONTROLLER_UVICORN_WORKERS} "
                f"--timeout-graceful-shutdown {CONTROLLER_GRACEFUL_TIMEOUT_SECONDS} "
                f"--log-config {CONTROLLER_LOG_CONFIG}"
            )
            run(c, cmd, attach_=True)


def _flower_running(pid, service):
    # A stale PID file must never let cleanup stop an unrelated process.
    command = subprocess.run(
        ["ps", "-ww", "-p", str(pid), "-o", "args="],
        capture_output=True,
        text=True,
        check=False,
    ).stdout.strip()
    python = FLOWER_BIN / "python"
    if service == "coordinator":
        return command == f"{python} -m exaflower.coordinator"
    return command.startswith(f"{python} {FLOWER_BIN / service} --insecure ")


def _stop_flower_service(pid_file, service):
    if not pid_file.exists():
        return
    pid = int(pid_file.read_text())
    if pid > 1 and _flower_running(pid, service):
        try:
            os.killpg(pid, signal.SIGTERM)
            deadline = time.monotonic() + (60 if service == "coordinator" else 10)
            while _flower_running(pid, service):
                if time.monotonic() >= deadline:
                    os.killpg(pid, signal.SIGKILL)
                    break
                sleep(0.2)
        except ProcessLookupError:
            # The service exited between the identity check and the signal.
            pass
    pid_file.unlink(missing_ok=True)


@task
def kill_flower(c):
    """Stop the coordinator first so it can cancel runs before SuperLink exits."""
    runtime = FLOWER_CONFIG_FILE.parent / "runtime"
    _stop_flower_service(FLOWER_CONFIG_FILE.with_suffix(".pid"), "coordinator")
    for pid_file in runtime.glob("nodes/*/service.pid"):
        _stop_flower_service(pid_file, "flower-supernode")
    _stop_flower_service(runtime / "link/service.pid", "flower-superlink")


def _start_flower_service(service, home, port, *args):
    home.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    env.update(
        {
            "VIRTUAL_ENV": str(FLOWER_BIN.parent),
            "PATH": f"{FLOWER_BIN}{os.pathsep}{env['PATH']}",
            "FLWR_HOME": str(home),
            "FLWR_TELEMETRY_ENABLED": "0",
            "FLWR_DISABLE_UPDATE_CHECK": "1",
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
        }
    )
    command = [str(FLOWER_BIN / "python")]
    if service == "coordinator":
        command.extend(["-m", "exaflower.coordinator"])
        env[FLOWER_CONFIG_ENV] = str(FLOWER_CONFIG_FILE)
        log_path = FLOWER_CONFIG_FILE.with_suffix(".log")
    else:
        command.extend([str(FLOWER_BIN / service), "--insecure", "--host", "127.0.0.1"])
        command.extend(["--port", str(port), *args])
        log_path = home / "service.log"

    with log_path.open("w") as log:
        process = subprocess.Popen(
            command,
            cwd=FLOWER_DIR if service == "coordinator" else home,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    pid_file = log_path.with_suffix(".pid")
    try:
        pid_file.write_text(str(process.pid))
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            if process.poll() is not None:
                raise RuntimeError(f"{service} startup failed, inspect {log_path}")
            if _flower_ready(service, port):
                return
            sleep(0.2)
        raise TimeoutError(f"{service} startup timed out, inspect {log_path}")
    except BaseException:
        if process.poll() is None:
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
        pid_file.unlink(missing_ok=True)
        raise


def _flower_ready(service, port):
    if service != "coordinator":
        with socket.socket() as sock:
            return sock.connect_ex(("127.0.0.1", port)) == 0
    with requests.Session() as session:
        session.trust_env = False
        try:
            return session.get(f"http://127.0.0.1:{port}/readyz", timeout=3).ok
        except (requests.ConnectionError, requests.Timeout):
            return False


@task
def start_flower(c):
    """Start a local SuperLink, one SuperNode per worker and the coordinator."""
    deployment = toml.load(DEPLOYMENT_CONFIG_FILE)
    if not deployment.get("flower", {}).get("enabled"):
        raise ValueError("Enable Flower in .deployment.toml and run inv create-configs")
    if not FLOWER_CONFIG_FILE.is_file():
        raise FileNotFoundError("Run inv create-configs before starting Flower")
    coordinator, nodes = _local_flower_config(deployment)
    if toml.load(FLOWER_CONFIG_FILE) != coordinator:
        raise ValueError("Flower settings changed. Run inv create-configs")
    for worker, (_, scratch) in nodes.items():
        config = _load_worker_config(worker)
        if not config or config["flower"]["scratch_root"] != scratch:
            raise ValueError("Worker settings changed. Run inv create-configs")
    for program in ("python", "flower-superlink", "flower-supernode", "flwr"):
        if not (FLOWER_BIN / program).is_file():
            raise FileNotFoundError("Run uv sync --locked --project exaflow-flower")

    kill_flower(c)
    port = coordinator["server"]["port"]
    address = coordinator["superlink"]["address"]
    link_port = int(address.rsplit(":", 1)[1])
    for local_port in [port, link_port, *(node[0] for node in nodes.values())]:
        with socket.socket() as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.bind(("127.0.0.1", local_port))

    runtime = FLOWER_CONFIG_FILE.parent / "runtime"
    try:
        _start_flower_service(
            "flower-superlink",
            runtime / "link",
            link_port,
            "--disable-runtime-dependency-installation",
        )
        for worker, (node_port, scratch) in nodes.items():
            Path(scratch).mkdir(mode=0o700, parents=True, exist_ok=True)
            _start_flower_service(
                "flower-supernode",
                runtime / "nodes" / worker,
                node_port,
                "--superlink",
                address,
                "--node-config",
                f"worker-id={json.dumps(worker)} scratch-root={json.dumps(scratch)}",
            )
        _start_flower_service("coordinator", runtime / "coordinator", port)
    except BaseException:
        kill_flower(c)
        raise
    message("Flower services ready.", Level.SUCCESS)


@task
def deploy(
    c,
    install_dep=True,
    log_level=None,
    framework_log_level=None,
    exareme3_algorithm_folders=None,
    flower_algorithm_folders=None,
    no_structure_data=False,
):
    """
    Install dependencies, (re)create all the containers and (re)start all the api.

    :param install_dep: Install dependencies or not.
    :param log_level: Used for the dev logs. If not provided, it looks in the `DEPLOYMENT_CONFIG_FILE`.
    :param framework_log_level: Used for the engine api. If not provided, it looks in the `DEPLOYMENT_CONFIG_FILE`.
    :param exareme3_algorithm_folders: Used from the api. If not provided, it looks in the `DEPLOYMENT_CONFIG_FILE`.
    :param flower_algorithm_folders: Comma-separated Flower specification directories for the controller.
    :param no_structure_data: Do not structure data on the folder `tests/test_data/.data_paths`.
    """

    if not log_level:
        log_level = get_deployment_config("log_level")

    if not framework_log_level:
        framework_log_level = get_deployment_config("framework_log_level")

    if not exareme3_algorithm_folders:
        exareme3_algorithm_folders = get_deployment_config("exareme3_algorithm_folders")

    start_aggregation_server_ = get_deployment_config(
        "aggregation_server", subconfig="enabled"
    )

    flower_enabled = toml.load(DEPLOYMENT_CONFIG_FILE).get("flower", {}).get("enabled")
    if install_dep:
        install_dependencies(c)
        if flower_enabled:
            run(c, f"uv sync --locked --project {shlex.quote(str(FLOWER_DIR))}")

    # Start WORKER api
    config_files = [WORKERS_CONFIG_DIR / file for file in listdir(WORKERS_CONFIG_DIR)]
    if not config_files:
        message(
            f"There are no worker config files to be used for deployment. Folder: {WORKERS_CONFIG_DIR}",
            Level.WARNING,
        )
        sys.exit(1)

    worker_ids = []
    for worker_config_file in config_files:
        with open(worker_config_file) as fp:
            worker_config = toml.load(fp)
        worker_ids.append(worker_config["identifier"])

    if not no_structure_data:
        _structure_data()

    worker_ids.sort()  # Sorting the ids protects removing a similarly named id, localworker1 would remove localworker10.
    if flower_enabled:
        start_flower(c)
    else:
        kill_flower(c)
    try:
        if start_aggregation_server_:
            start_aggregation_server(c, detached=True)

        start_worker(
            c,
            all_=True,
            framework_log_level=framework_log_level,
            detached=True,
            exareme3_algorithm_folders=exareme3_algorithm_folders,
        )

        # Start CONTROLLER service
        start_controller(
            c,
            detached=True,
            exareme3_algorithm_folders=exareme3_algorithm_folders,
            flower_algorithm_folders=flower_algorithm_folders,
        )
    except BaseException:
        if flower_enabled:
            kill_flower(c)
        raise


@task
def attach(c, worker=None, controller=False, db=None):
    """
    Attach to a worker/controller service or a db container.

    :param worker: The worker service name to which to attach.
    :param controller: Attach to controller flag.
    :param db: The db container name to which to attach.
    """
    if (worker or controller) and not (worker and controller):
        fname = worker or "controller"
        outpath = OUTDIR / (fname + ".out")
        cmd = f"tail -f {outpath}"
        run(c, cmd, attach_=True)
    elif db:
        run(c, f"docker exec -it {db} mclient db", attach_=True)
    else:
        message("You must attach to Worker, Controller or DB", Level.WARNING)
        sys.exit(1)


def _on_rm_error(func, path, exc_info):
    """
    If removing a file/dir fails due to permissions, chmod it and retry.
    """
    exc = exc_info[1]
    if isinstance(exc, PermissionError):
        try:
            os.chmod(path, stat.S_IWUSR | stat.S_IREAD | stat.S_IEXEC)
            func(path)
        except Exception:
            raise
    else:
        raise exc


@task
def cleanup(c):
    """Stop worker/controller services and delete DuckDB files."""
    _kill_controller(
        c, _controller_stop_timeout(None, CONTROLLER_RESTART_TIMEOUT_SECONDS)
    )
    kill_flower(c)
    kill_aggregation_server(c)
    kill_worker(c, all_=True)

    # Remove any DuckDB files referenced in worker configs (in case they live elsewhere)
    if WORKERS_CONFIG_DIR.exists():
        config_defined_paths = set()
        for config_file in WORKERS_CONFIG_DIR.glob("*.toml"):
            with open(config_file) as fp:
                worker_config = toml.load(fp)
            duckdb_path = worker_config.get("duckdb", {}).get("path")
            if duckdb_path:
                config_defined_paths.add(_expand_path(duckdb_path))

    clean_data_paths()
    if OUTDIR.exists():
        message(f"Removing {OUTDIR}...", level=Level.HEADER)
        for outpath in OUTDIR.glob("*.out"):
            outpath.unlink()
        OUTDIR.rmdir()
        message("Ok", level=Level.SUCCESS)

    if CLEANUP_DIR.exists():
        message(f"Removing {CLEANUP_DIR}...", level=Level.HEADER)
        for cleanup_file in CLEANUP_DIR.glob("*.toml"):
            cleanup_file.unlink()
        CLEANUP_DIR.rmdir()
        message("Ok", level=Level.SUCCESS)


def clean_data_paths():
    combined_root_path = TEST_DATA_FOLDER / ".data_paths"

    if combined_root_path.exists():
        # Recursively find *all* .duckdb files
        for duckdb_path in combined_root_path.rglob("*.duckdb"):
            clean_duckdb(duckdb_path)

        try:
            message(
                f"Removing directory {combined_root_path} recursively...",
                level=Level.HEADER,
            )
            shutil.rmtree(combined_root_path, onerror=_on_rm_error)
            message("Ok", level=Level.SUCCESS)
        except Exception as exc:
            message(
                f"Failed to remove {combined_root_path}: {exc}",
                Level.WARNING,
            )


def clean_duckdb(duckdb_path):
    duckdb_path = _expand_path(duckdb_path)
    try:
        if duckdb_path.exists():
            message(f"Removing {duckdb_path}...", level=Level.HEADER)
            duckdb_path.unlink()
            message("Ok", level=Level.SUCCESS)
    except Exception as e:  # noqa: BLE001
        print(f"Error deleting {duckdb_path}: {e}")


def run(
    c,
    cmd,
    attach_=False,
    wait=True,
    warn=False,
    raise_error=False,
    show_ok=True,
    env=None,
    spin=True,
):
    if attach_:
        c.run(cmd, pty=True, env=env)
        return

    if not wait:
        # TODO disown=True will make c.run(..) return immediately
        c.run(cmd, disown=True, env=env)
        # TODO wait is False to get in here
        # nevertheless, it will wait (sleep) for 4 seconds here, why??
        spin_wheel(time=4)
        if show_ok:
            message("Ok", Level.SUCCESS)
        return

    if not spin:
        result = c.run(cmd, warn=warn, env=env)
        if show_ok:
            message("Ok", Level.SUCCESS)
        return result

    # TODO this is supposed to run when wait=True, yet asynchronous=True
    promise = c.run(cmd, asynchronous=True, warn=warn, env=env)
    # TODO and then it blocks here, what is the point of asynchronous=True?
    spin_wheel(promise=promise)
    stderr = promise.runner.stderr
    if stderr and raise_error:
        raise UnexpectedExit(stderr)
    result = promise.join()
    if show_ok:
        message("Ok", Level.SUCCESS)
    return result


class Level(Enum):
    HEADER = ("cyan", 1)
    BODY = ("white", 2)
    SUCCESS = ("green", 1)
    ERROR = ("red", 1)
    WARNING = ("yellow", 1)


def message(msg, level=Level.BODY):
    if msg.endswith("..."):
        end = ""
    else:
        end = "\n"
    color, indent_level = level.value
    prfx = "  " * indent_level
    msg = colored(msg, color)
    print(indent(msg, prfx), end=end, flush=True)


wheel = cycle(r"-\|/")


def spin_wheel(promise=None, time=None):
    dt = 0.15
    if promise is not None:
        print("  ", end="")
        for frame in wheel:
            print(frame + "  ", sep="", end="", flush=True)
            sleep(dt)
            print("\b\b\b", sep="", end="", flush=True)
            if promise.runner.process_is_finished:
                print("\b\b", end="")
                break
    elif time:
        print("  ", end="")
        for frame in wheel:
            print(frame + "  ", sep="", end="", flush=True)
            sleep(dt)
            print("\b\b\b", sep="", end="", flush=True)
            time -= dt
            if time <= 0:
                print("\b\b", end="")
                break


def get_deployment_config(config, subconfig=None):
    if not Path(DEPLOYMENT_CONFIG_FILE).is_file():
        raise FileNotFoundError(
            f"Please provide a --{config} parameter or create a deployment config file '{DEPLOYMENT_CONFIG_FILE}'"
        )
    with open(DEPLOYMENT_CONFIG_FILE) as fp:
        if subconfig:
            return toml.load(fp)[config][subconfig]
        return toml.load(fp)[config]


def get_controller_port(default=5000):
    try:
        return int(get_deployment_config("controller", "port"))
    except (FileNotFoundError, KeyError, TypeError, ValueError):
        return default


def get_worker_ids(all_=False, worker=None):
    worker_ids = []
    if all_:
        for worker_config_file in listdir(WORKERS_CONFIG_DIR):
            filename = Path(worker_config_file).stem
            worker_ids.append(filename)
    elif worker:
        worker_config_file = WORKERS_CONFIG_DIR / f"{worker}.toml"
        if not Path(worker_config_file).is_file():
            message(
                f"The configuration file for worker '{worker}', does not exist in directory '{WORKERS_CONFIG_DIR}'",
                Level.ERROR,
            )
            sys.exit(1)
        filename = Path(worker_config_file).stem
        worker_ids.append(filename)
    else:
        message(
            "Please specify a worker using --worker <worker> or use --all",
            Level.WARNING,
        )
        sys.exit(1)

    return worker_ids
