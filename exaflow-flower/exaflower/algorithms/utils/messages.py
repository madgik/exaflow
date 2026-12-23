"""Message exchange and local data access for Flower apps."""

from pathlib import Path

from flwr.app import ConfigRecord
from flwr.app import Message
from flwr.app import RecordDict

from exaflower.algorithm_input import Role
from exaflower.algorithms.utils.prepared_data import read_data
from exaflower.algorithms.utils.prepared_data import read_manifest
from exaflower.registry import Run


def reply(message, **values):
    return Message(RecordDict({"data": ConfigRecord(values)}), reply_to=message)


def inputs(context, message):
    run = Run.model_validate(context.run_config)
    worker = context.node_config["worker-id"]
    root = Path(context.node_config["scratch-root"])
    if worker not in run.roles or message.content["data"]["worker"] != worker:
        raise ValueError("Unexpected participant")
    manifest = read_manifest(root, run.context_id, worker)
    if manifest.algorithm.name != run.algorithm:
        raise ValueError("Unexpected algorithm")
    if manifest.schema_signature() != message.content["data"]["columns"]:
        raise ValueError("Prepared schema changed")
    return run, root, manifest


def load_data(context, message, role: Role):
    """Return the local Arrow table, manifest and resolved parameters for a role."""
    run, root, manifest = inputs(context, message)
    table = read_data(root, manifest, role)
    return table, manifest, run.parameters


def exchange(grid, action, requests, timeout):
    messages = [
        Message(
            RecordDict({"data": ConfigRecord(payload)}),
            dst_node_id=node,
            message_type=action,
            ttl=timeout,
        )
        for node, payload in requests.items()
    ]
    replies = {}
    for message in grid.send_and_receive(messages, timeout=timeout):
        if message.has_error():
            raise RuntimeError(f"Worker failed during {action}")
        replies[message.metadata.src_node_id] = message.content["data"]
    if replies.keys() != requests.keys():
        raise TimeoutError(f"Missing replies during {action}")
    return replies
