from pydantic import BaseModel
from pydantic import ConfigDict
from pydantic import PositiveInt

from exaflow.controller import config


class FlowerSettings(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    enabled: bool
    coordinator_url: str
    max_concurrent_runs: PositiveInt
    timeout: PositiveInt


settings = FlowerSettings.model_validate(config.flower)
