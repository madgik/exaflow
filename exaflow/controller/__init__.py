import base64
import binascii
import os
from enum import Enum
from enum import unique
from importlib.resources import open_binary

import envtoml
from pydantic import SecretBytes

from exaflow import AttrDict
from exaflow import controller
from exaflow.grpc_options import grpc_max_message_mb

BACKGROUND_LOGGER_NAME = "controller_background_service"


@unique
class DeploymentType(str, Enum):
    LOCAL = "LOCAL"
    KUBERNETES = "KUBERNETES"


def _ensure_grpc_message_config(cfg: AttrDict) -> None:
    grpc_cfg = getattr(cfg, "grpc", None)
    if not isinstance(grpc_cfg, AttrDict):
        grpc_cfg = AttrDict({})
    grpc_cfg.max_message_mb = grpc_max_message_mb(grpc_cfg.get("max_message_mb"))
    cfg.grpc = grpc_cfg


def _ensure_aggregation_config(cfg: AttrDict) -> None:
    aggregation = cfg.setdefault("aggregation_server", AttrDict({"enabled": False}))
    aggregation.dns = aggregation.get("dns") or None


def _ensure_log_levels(cfg: AttrDict) -> None:
    for name in ("log_level", "framework_log_level"):
        value = cfg.get(name)
        if isinstance(value, str):
            value = value.strip()
        cfg[name] = "INFO" if value is None or value == "" else value


def _ensure_output_signing_key(cfg: AttrDict) -> None:
    secret = cfg.get("output_signing_key", "")
    message = (
        "OUTPUT_SIGNING_KEY must contain at least 32 random bytes, "
        "encoded as standard Base64."
    )
    if not isinstance(secret, str):
        raise ValueError(message)
    try:
        key = base64.b64decode(secret, validate=True)
    except (ValueError, binascii.Error):
        raise ValueError(message) from None
    if secret and len(key) < 32:
        raise ValueError(message)
    cfg.output_signing_key = SecretBytes(key)


# Initializing the configurations from the config file
config = None
if config_file := os.getenv("EXAFLOW_CONTROLLER_CONFIG_FILE"):
    with open(config_file, "rb") as fp:
        config = AttrDict(envtoml.load(fp))
else:
    with open_binary(controller, "config.toml") as fp:
        config = AttrDict(envtoml.load(fp))

_ensure_grpc_message_config(config)
_ensure_aggregation_config(config)
_ensure_log_levels(config)
_ensure_output_signing_key(config)

worker_landscape_aggregator = None
