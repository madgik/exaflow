"""Train and evaluate a federated XGBoost ensemble."""

from typing import Literal

from flwr.serverapp.strategy.strategy_utils import aggregate_bagging
from pydantic import BaseModel
from pydantic import ConfigDict
from pydantic import Field
from pydantic import PositiveInt


class Evaluation(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    worker_id: str
    n_evaluation: PositiveInt
    log_loss: float = Field(ge=0)
    auc: float | None = Field(ge=0, le=1)
    auc_unavailable_reason: Literal["single_class"] | None = None


class Result(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    n_train: PositiveInt
    n_evaluation: PositiveInt
    log_loss: float = Field(ge=0)
    rounds_completed: PositiveInt
    evaluation_by_worker: list[Evaluation]


def result(counts, rounds, metrics) -> Result:
    entries = []
    for worker, values in sorted(metrics.items()):
        entry = Evaluation.model_validate({"auc": None, **values, "worker_id": worker})
        if entry.n_evaluation != counts[worker]["validation"]:
            raise ValueError("Evaluation row count differs from prepared data")
        entries.append(entry)
    count = sum(item.n_evaluation for item in entries)
    loss = sum(item.n_evaluation * item.log_loss for item in entries)
    return Result(
        n_train=sum(rows.get("training", 0) for rows in counts.values()),
        rounds_completed=rounds,
        n_evaluation=count,
        log_loss=loss / count,
        evaluation_by_worker=entries,
    )


def execute(send, counts, parameters) -> Result:
    model = b""
    for _ in range(parameters["num_rounds"]):
        for update in send("train", "training", model=model).values():
            if len(update["trees"]) != parameters["local_rounds"]:
                raise ValueError("Unexpected number of local trees")
            for tree in update["trees"]:
                model = aggregate_bagging(model, tree)
    metrics = send("evaluate", "validation", model=model)
    return result(counts, parameters["num_rounds"], metrics)
