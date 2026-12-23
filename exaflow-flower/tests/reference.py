"""Independent distributed reference using prediction margins, without tree merging."""

import numpy as np
import xgboost as xgb
from sklearn.metrics import log_loss
from sklearn.metrics import roc_auc_score

from tests.fixtures import cohort


def matrix(seed, size):
    table = cohort(seed, size)
    groups = table["group"].to_numpy()
    features = np.column_stack([table["x"].to_numpy(), groups == 1, groups == 2])
    return xgb.DMatrix(features, label=table["outcome"].to_numpy() == 1, nthread=1)


def reference(rounds=5, local_rounds=1):
    training = [matrix(10, 100), matrix(20, 200)]
    validation = [matrix(11, 40), matrix(21, 80)]
    datasets = training + validation
    margins = [np.zeros(d.num_row(), dtype=np.float32) for d in datasets]
    for _ in range(rounds):
        updates = []
        for i, data in enumerate(training):
            data.set_base_margin(margins[i])
            booster = xgb.train(
                {
                    "objective": "binary:logistic",
                    "base_score": 0.5,
                    "max_bin": 32,
                    "tree_method": "hist",
                    "min_child_weight": 2.5,
                    "max_depth": 6,
                    "eta": 0.1,
                    "nthread": 1,
                    "seed": 0,
                },
                data,
                num_boost_round=local_rounds,
            )
            data.set_base_margin(np.zeros(data.num_row()))
            updates.append(booster)
        for i, data in enumerate(datasets):
            for booster in updates:
                margins[i] += booster.predict(data, output_margin=True)
    metrics = []
    for data, margin in zip(validation, margins[2:]):
        p = 1 / (1 + np.exp(-margin.astype(np.float64)))
        y = data.get_label()
        metrics.append((roc_auc_score(y, p), log_loss(y, p)))
    return metrics


def verify_result(result, rounds=5, local_rounds=1):
    expected = reference(rounds, local_rounds)
    assert result["rounds_completed"] == rounds
    assert result["n_train"] == 300
    assert result["n_evaluation"] == 120
    assert "auc" not in result
    entries = result["evaluation_by_worker"]
    assert [entry["worker_id"] for entry in entries] == ["worker1", "worker2"]
    assert [entry["n_evaluation"] for entry in entries] == [40, 80]
    for entry, (auc, loss) in zip(entries, expected, strict=True):
        np.testing.assert_allclose(
            [entry["auc"], entry["log_loss"]], [auc, loss], atol=1e-6
        )
    pooled = (expected[0][1] + 2 * expected[1][1]) / 3
    np.testing.assert_allclose(result["log_loss"], pooled, atol=1e-6)
