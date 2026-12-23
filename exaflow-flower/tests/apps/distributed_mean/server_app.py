from pydantic import BaseModel
from pydantic import ConfigDict
from pydantic import PositiveInt


class Result(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    mean: float
    count: PositiveInt


def execute(send, counts, parameters) -> Result:
    count = sum(rows["training"] for rows in counts.values())
    total = sum(row["total"] for row in send("train", "training").values())
    return Result(mean=total / count, count=count)
