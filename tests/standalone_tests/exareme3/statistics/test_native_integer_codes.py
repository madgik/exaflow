import numpy as np
import pandas as pd
import pytest

from exaflow.algorithms.exareme3.statistics import chi_squared
from exaflow.algorithms.exareme3.statistics import describe
from exaflow.algorithms.exareme3.statistics import fisher_exact
from exaflow.algorithms.exareme3.statistics.histogram import HistogramResultItem
from exaflow.algorithms.fedloom.statistics.histogram import CategoricalHistogram
from exaflow.algorithms.fedloom.statistics.histogram import GroupedHistogram
from exaflow.algorithms.fedloom.utils.aggregators.numpy_aggregator import (
    NumpyAggregator,
)
from exaflow.worker import config as worker_config
from exaflow.worker_communication import BadUserInput
from tests.standalone_tests.fedloom.utils.dummy_agg_client import DummyAggClient


def test_categorical_histogram_preserves_integer_numeric_order():
    agg = NumpyAggregator(DummyAggClient())
    hist = CategoricalHistogram(agg)
    values = np.array([10, 2, 1, 10, 2, 1], dtype=object)

    cats, counts = hist.compute(values)

    assert cats.tolist() == [1, 2, 10]
    assert all(isinstance(c, int) for c in cats.tolist())
    assert counts.tolist() == [2.0, 2.0, 2.0]


def test_grouped_histogram_keeps_native_int_levels_without_duplication():
    agg_client = DummyAggClient()
    grouped = GroupedHistogram(agg_client)
    data = pd.DataFrame(
        {
            "target_cat": pd.Series([1, 2, 10, pd.NA, 1, 2], dtype="Int32"),
            "target_num": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            "group_int": pd.Series([10, 1, 2, 1, pd.NA, 10], dtype="Int32"),
        }
    )
    metadata = {
        "target_cat": {
            "type": "nominal",
            "enumerations": {1: "One", 2: "Two", 10: "Ten"},
        },
        "target_num": {"type": "continuous"},
        "group_int": {
            "type": "nominal",
            "enumerations": {1: "G1", 2: "G2", 10: "G10"},
        },
    }

    cat_res = grouped.histogram(
        data=data,
        y_var="target_cat",
        x_vars=["group_int"],
        metadata=metadata,
        min_row_count=1,
    )
    assert cat_res.bins == [1, 2, 10]
    assert all(isinstance(b, int) for b in cat_res.bins)
    assert cat_res.counts == [2, 2, 1]
    assert cat_res.grouped["group_int"]["groups"] == [1, 2, 10]
    assert all(isinstance(g, int) for g in cat_res.grouped["group_int"]["groups"])
    assert cat_res.grouped["group_int"]["counts"] == [
        [None, 1, None],
        [None, None, 1],
        [1, 1, None],
    ]

    num_res = grouped.histogram(
        data=data,
        y_var="target_num",
        x_vars=["group_int"],
        metadata=metadata,
        bins=2,
        histogram_type="simple",
        min_row_count=1,
    )
    assert num_res.grouped["group_int"]["groups"] == [1, 2, 10]
    assert all(isinstance(g, int) for g in num_res.grouped["group_int"]["groups"])

    item = HistogramResultItem(
        var="target_cat",
        grouping_var="group_int",
        grouping_enum=10,
        bins=cat_res.bins,
        counts=cat_res.counts,
    )
    assert item.grouping_enum == 10 and isinstance(item.grouping_enum, int)
    assert item.bins == [1, 2, 10] and all(isinstance(b, int) for b in item.bins)


def test_describe_preserves_native_int_dataset_and_nominal_counts(monkeypatch):
    monkeypatch.setattr(worker_config.privacy, "minimum_row_count", 1)
    agg_client = DummyAggClient()
    data = pd.DataFrame(
        {
            "dataset": pd.Series([12, 12, 15, 15], dtype="Int32"),
            "grade": pd.Series([1, 2, 2, pd.NA], dtype="Int32"),
        }
    )

    payload = describe.local_step(
        agg_client=agg_client,
        data=data,
        variable_names=["grade"],
        numerical_vars=[],
        nominal_vars=["grade"],
        nominal_levels={"grade": [1, 2]},
        integer_vars=[],
    )

    assert sorted(rec["dataset"] for rec in payload["recs"]) == [12, 15]
    assert all(isinstance(rec["dataset"], int) for rec in payload["recs"])
    records = [
        describe.Variable.from_record(rec)
        for rec in payload["recs"] + payload["global_recs"]
    ]
    per_ds = [r for r in records if isinstance(r.dataset, int)]
    assert sorted(r.dataset for r in per_ds) == [12, 15]
    global_rec = next(r for r in records if r.dataset == "all datasets")
    assert global_rec.data.counts == {"1": 1, "2": 2}


@pytest.mark.parametrize(
    "positive_x, positive_y, expected_odds",
    [(1, 1, 6), (0, 1, 1 / 6), (1, 0, 1 / 6), (0, 0, 6)],
)
def test_fisher_uses_declared_levels_when_a_worker_has_only_one_factor_level(
    monkeypatch, positive_x, positive_y, expected_odds
):
    data = pd.DataFrame({"factor": [0, 0, 0], "outcome": [0, 0, 1]}, dtype="Int32")
    metadata = {
        name: {"type": "binary", "enumerations": {0: "No", 1: "Yes"}}
        for name in data.columns
    }

    rows = [1 - positive_x, positive_x]
    columns = [1 - positive_y, positive_y]

    def aggregate_table(self, local):
        order = np.ix_(rows, columns)
        np.testing.assert_array_equal(local, np.array([[2, 1], [0, 0]])[order])
        return local + np.array([[0, 0], [1, 3]])[order]

    monkeypatch.setattr(NumpyAggregator, "fed_sum", aggregate_table)
    monkeypatch.setattr(
        NumpyAggregator, "fed_union", lambda *_: pytest.fail("unexpected union")
    )
    args = (
        DummyAggClient(),
        data,
        metadata,
        "factor",
        "outcome",
        positive_x,
        positive_y,
    )
    odds, p_value, x_labels, y_labels = fisher_exact.fisher_exact_local_step(*args)
    assert x_labels == rows
    assert y_labels == columns
    assert odds == pytest.approx(expected_odds)
    assert p_value == pytest.approx(17 / 35)

    data.loc[0, "factor"] = 2
    with pytest.raises(BadUserInput, match="undeclared binary codes"):
        fisher_exact.fisher_exact_local_step(*args)


def test_chi_squared_and_fisher_exact_preserve_native_int_labels():
    agg_client = DummyAggClient()
    data = pd.DataFrame(
        {
            "factor": pd.Series([0, 0, 1, 1], dtype="Int32"),
            "outcome": pd.Series([0, 1, 0, 1], dtype="Int32"),
        }
    )
    metadata = {
        "factor": {"type": "binary", "enumerations": {0: "No", 1: "Yes"}},
        "outcome": {"type": "binary", "enumerations": {0: "Neg", 1: "Pos"}},
    }

    chi_res = chi_squared.chi_squared_local_step(
        agg_client=agg_client,
        data=data,
        metadata=metadata,
        factor="factor",
        outcome="outcome",
    )
    chi_model = chi_squared.ChiSquaredResult(
        chi2=chi_res[0],
        p_value=chi_res[1],
        dof=chi_res[2],
        expected=chi_res[3],
        x_labels=chi_res[4],
        y_labels=chi_res[5],
    )
    assert chi_model.x_labels == [0, 1]
    assert chi_model.y_labels == [0, 1]
    assert all(isinstance(v, int) for v in chi_model.x_labels + chi_model.y_labels)

    fisher_res = fisher_exact.fisher_exact_local_step(
        agg_client=agg_client,
        data=data,
        metadata=metadata,
        factor="factor",
        outcome="outcome",
        positive_class_x=1,
        positive_class_y=1,
    )
    fisher_model = fisher_exact.FisherExactResult(
        odds_ratio=fisher_res[0],
        p_value=fisher_res[1],
        x_labels=fisher_res[2],
        y_labels=fisher_res[3],
    )
    assert fisher_model.x_labels == [0, 1]
    assert fisher_model.y_labels == [0, 1]
    assert all(
        isinstance(v, int) for v in fisher_model.x_labels + fisher_model.y_labels
    )
