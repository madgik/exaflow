"""Flower participant discovery and execution."""

import json
import sys
import time

import httpx
from flwr.app import Context
from flwr.serverapp import Grid
from flwr.serverapp import ServerApp

from exaflower.algorithms.utils import exchange
from exaflower.registry import Run
from exaflower.registry import resolve

app = ServerApp()


def execute(grid: Grid, run: Run):
    algorithm = resolve(run.algorithm)
    params = run.parameters
    deadline = time.monotonic() + run.message_timeout
    nodes = list(grid.get_node_ids())
    while len(nodes) < len(run.roles):
        if time.monotonic() >= deadline:
            raise TimeoutError("Waiting for Flower workers")
        time.sleep(0.5)
        nodes = list(grid.get_node_ids())

    participants = {}
    replies = exchange(grid, "query", {node: {} for node in nodes}, run.message_timeout)
    for node, info in replies.items():
        worker = info["worker"]
        if worker in run.roles:
            if worker in participants:
                raise ValueError("Duplicate worker identity")
            if set(run.roles[worker]) != {
                "training",
                "validation",
            }.intersection(info):
                raise ValueError("Prepared roles do not match the execution")
            participants[worker] = (node, info)
    if participants.keys() != set(run.roles):
        raise ValueError("Missing selected workers")
    if len({info["columns"] for _, info in participants.values()}) != 1:
        raise ValueError("Inconsistent worker schemas")

    def send(action, role=None, **payload):
        selected = {
            worker: participants[worker]
            for worker in sorted(participants)
            if role is None or role in participants[worker][1]
        }
        requests = {
            node: {**payload, "worker": worker, "columns": info["columns"]}
            for worker, (node, info) in selected.items()
        }
        replies = exchange(grid, action, requests, run.message_timeout)
        return {worker: replies[node] for worker, (node, _) in selected.items()}

    counts = {
        worker: {role: info[role] for role in run.roles[worker]}
        for worker, (_, info) in participants.items()
    }
    result = algorithm.server.execute(send, counts, params)
    send("query.finish")
    return {
        "algorithm": run.algorithm,
        "counts": counts,
        "result": result.model_dump(mode="json", exclude_unset=True),
    }


@app.main()
def main(grid: Grid, context: Context) -> None:
    run = Run.model_validate(context.run_config)
    output = execute(grid, run)
    if run.completion_port:
        httpx.post(
            f"http://127.0.0.1:{run.completion_port}/executions/{run.context_id}/completion",
            json=output,
            headers={"flower-attempt": run.attempt},
            timeout=10,
            trust_env=False,
        ).raise_for_status()
        return
    sys.stdout.write(
        "EXAFLOW_RESULT=" + json.dumps(output["result"], allow_nan=False) + "\n"
    )
