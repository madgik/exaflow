"""Only packages installed in the Flower bundle can provide algorithms."""

import json
from dataclasses import dataclass
from functools import cache
from importlib import import_module
from pathlib import Path
from types import ModuleType
from uuid import UUID

from flwr.clientapp import ClientApp
from pydantic import BaseModel
from pydantic import ConfigDict
from pydantic import Field
from pydantic import Json


@dataclass(frozen=True)
class Algorithm:
    server: ModuleType
    client: ClientApp
    requires_validation: bool
    defaults: dict

    def with_defaults(self, parameters):
        supplied = {k: v for k, v in (parameters or {}).items() if v is not None}
        return {**self.defaults, **supplied}


@cache
def installed():
    return discover(Path(__file__).parent / "algorithms", "exaflower.algorithms")


def discover(root, namespace):
    catalog = {}
    seen = set()
    for path in sorted(root.rglob("*.json")):
        spec = json.loads(path.read_bytes())
        name = spec["name"]
        if (
            spec["type"] != "flower"
            or spec.get("components")
            or name != path.stem
            or name != path.parent.name
            or not name.isidentifier()
            or name in seen
            or type(spec["enabled"]) is not bool
            or type(spec.get("requires_validation_datasets", False)) is not bool
        ):
            raise ValueError(f"Invalid or duplicate Flower algorithm in {path}")
        seen.add(name)
        if not spec["enabled"]:
            continue
        package = ".".join((namespace, *path.parent.relative_to(root).parts))
        server = import_module(f"{package}.server_app")
        client = import_module(f"{package}.client_app").app
        if not isinstance(client, ClientApp) or not callable(server.execute):
            raise ValueError(f"Inconsistent implementation for {name}")
        catalog[name] = Algorithm(
            server=server,
            client=client,
            requires_validation=spec.get("requires_validation_datasets", False),
            defaults={
                key: param["default"]
                for key, param in (spec.get("parameters") or {}).items()
                if "default" in param
            },
        )
    return catalog


def resolve(name):
    if name not in installed():
        raise ValueError("Unknown Flower algorithm")
    return installed()[name]


class Run(BaseModel):
    model_config = ConfigDict(extra="forbid")
    algorithm: str
    attempt: str
    parameters: Json[dict]
    completion_port: int = Field(alias="completion-port", ge=0, le=65535)
    message_timeout: int = Field(alias="message-timeout", gt=0)
    roles: Json[dict[str, list[str]]]
    context_id: UUID = Field(alias="context-id")
