"""Dispatch worker messages to installed Flower algorithms."""

from pathlib import Path

from flwr.app import Context
from flwr.app import Message
from flwr.clientapp import ClientApp

from exaflower.algorithms.utils import delete_data
from exaflower.algorithms.utils import inputs
from exaflower.algorithms.utils import read_data
from exaflower.algorithms.utils import read_manifest
from exaflower.algorithms.utils import reply
from exaflower.registry import Run
from exaflower.registry import resolve


class DispatchClient(ClientApp):
    def __call__(self, message: Message, context: Context) -> Message:
        run = Run.model_validate(context.run_config)
        algorithm = resolve(run.algorithm)
        action = message.metadata.message_type
        worker = context.node_config["worker-id"]
        if action == "query":
            if worker not in run.roles:
                return reply(message, worker=worker)
            root = Path(context.node_config["scratch-root"])
            manifest = read_manifest(root, run.context_id, worker)
            if manifest.algorithm.name != run.algorithm:
                raise ValueError("Unexpected algorithm")
            for role in manifest.rows:
                read_data(root, manifest, role)
            return reply(
                message,
                worker=worker,
                columns=manifest.schema_signature(),
                **manifest.rows,
            )
        if action == "query.finish":
            _, root, _ = inputs(context, message)
            delete_data(root, run.context_id)
            return reply(message, finished=True)
        return algorithm.client(message, context)


app = DispatchClient()
