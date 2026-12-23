"""Configuration for the coordinator process."""

import os
from functools import cached_property
from pathlib import Path
from typing import Literal

import envtoml
from pydantic import BaseModel
from pydantic import ConfigDict
from pydantic import Field
from pydantic import PositiveInt
from pydantic import model_validator


class Settings(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class ServerSettings(Settings):
    # The ServerApp posts completion reports over IPv4 loopback.
    host: Literal["127.0.0.1", "0.0.0.0"]
    port: int = Field(ge=1, le=65535)


class SuperLinkSettings(Settings):
    address: str = Field(pattern=r"^[a-zA-Z0-9._-]+:[0-9]{1,5}$")
    cli_timeout: PositiveInt
    ca_certificate: str = ""
    generation_file: str = ""

    @cached_property
    def endpoint(self) -> tuple[str, int]:
        host, port = self.address.rsplit(":", 1)
        return host, int(port)

    @model_validator(mode="after")
    def validate_port(self):
        if not 1 <= self.endpoint[1] <= 65535:
            raise ValueError("Invalid SuperLink port")
        return self


class ExecutionSettings(Settings):
    poll_interval: float = Field(gt=0, allow_inf_nan=False)
    retention: PositiveInt
    max_concurrent_runs: PositiveInt = 1
    message_timeout: PositiveInt


class CoordinatorSettings(Settings):
    server: ServerSettings
    superlink: SuperLinkSettings
    execution: ExecutionSettings


def load_config() -> CoordinatorSettings:
    path = os.getenv("EXAFLOW_FLOWER_COORDINATOR_CONFIG_FILE") or Path(
        __file__
    ).with_name("config.toml")
    with open(path, "rb") as fp:
        return CoordinatorSettings.model_validate(envtoml.load(fp))
