"""Worker-local XGBoost training and evaluation."""

import numpy as np
import xgboost as xgb
from flwr.app import Context
from flwr.app import Message
from flwr.clientapp import ClientApp
from sklearn.metrics import roc_auc_score

from exaflower.algorithms.utils import load_data
from exaflower.algorithms.utils import reply

app = ClientApp()


def encode(table, algorithm, metadata, positive_class):
    features = []
    for name in algorithm.x:
        values = table[name].to_numpy()
        codes = metadata[name].codes
        if codes is None:
            features.append(values)
        else:
            features.extend(values == level for level in codes)
    x = np.column_stack(features).astype(np.float32)
    if not np.isfinite(x).all():
        raise ValueError("Non-finite features")
    y = table[algorithm.y[0]].to_numpy()
    return x, (y == positive_class).astype(np.int32)


def train_local(data, model: bytes, run: dict, min_child_weight: float) -> list[bytes]:
    x, y = data
    params = {
        "objective": "binary:logistic",
        "device": "cpu",
        "tree_method": "hist",
        "base_score": 0.5,
        "max_bin": 32,
        "min_child_weight": min_child_weight,
        "learning_rate": run["learning_rate"],
        "max_depth": run["max_depth"],
        "seed": run["seed"],
        "nthread": 1,
    }
    booster = xgb.train(
        params,
        xgb.DMatrix(x, label=y, nthread=1),
        num_boost_round=run["local_rounds"],
        xgb_model=bytearray(model) if model else None,
    )
    # Flower's bagging helper appends one boosting iteration per call.
    end = booster.num_boosted_rounds()
    return [
        bytes(booster[i : i + 1].save_raw(raw_format="json"))
        for i in range(end - run["local_rounds"], end)
    ]


def evaluate_local(data, model: bytes) -> dict:
    x, y = data
    booster = xgb.Booster(params={"nthread": 1, "device": "cpu"})
    booster.load_model(bytearray(model))
    prediction = booster.inplace_predict(x).astype(np.float64)
    if not np.isfinite(prediction).all():
        raise ValueError("Non-finite predictions")
    p = np.clip(prediction, 1e-15, 1 - 1e-15)
    loss = -np.mean(y * np.log(p) + (1 - y) * np.log1p(-p))
    metrics = {"n_evaluation": len(y), "log_loss": float(loss)}
    if np.unique(y).size == 2:
        metrics["auc"] = float(roc_auc_score(y, prediction))
    else:
        metrics["auc_unavailable_reason"] = "single_class"
    return metrics


def local_data(context, message, role):
    table, manifest, params = load_data(context, message, role)
    data = encode(
        table, manifest.algorithm, manifest.metadata, params["positive_class"]
    )
    return data, params, manifest.minimum_row_count / 4


@app.train()
def train(message: Message, context: Context) -> Message:
    data, params, floor = local_data(context, message, "training")
    trees = train_local(data, message.content["data"]["model"], params, floor)
    return reply(message, trees=trees)


@app.evaluate()
def evaluate(message: Message, context: Context) -> Message:
    data, _, _ = local_data(context, message, "validation")
    metrics = evaluate_local(data, message.content["data"]["model"])
    return reply(message, **metrics)
