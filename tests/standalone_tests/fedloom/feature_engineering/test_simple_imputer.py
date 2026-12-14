"""Pooled imputation, approved category counts and fitted-object regressions."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import pytest
from sklearn.impute import SimpleImputer as ReferenceImputer

from exaflow.algorithms.fedloom import SimpleImputer
from exaflow.algorithms.fedloom.compose import ColumnTransformer
from exaflow.algorithms.fedloom.exceptions import FedErrorReason
from exaflow.algorithms.fedloom.exceptions import FedObservationError
from exaflow.algorithms.fedloom.exceptions import FedStateError
from exaflow.algorithms.fedloom.exceptions import FedValueError
from exaflow.algorithms.fedloom.utils.interfaces import Transformer
from tests.standalone_tests.fedloom.utils.dummy_agg_client import DummyAggClient
from tests.standalone_tests.fedloom.utils.simulated_agg_client import (
    AggregationCoordinator,
)
from tests.standalone_tests.fedloom.utils.simulated_agg_client import SimulatedAggClient


def fit(data, strategy="mean", *, model=None, client=None, categorical=None, **options):
    model = SimpleImputer(strategy=strategy, **options) if model is None else model
    categorical = [] if categorical is None else categorical
    numerical = [name for name in data if name not in categorical]
    assert (
        model.fit(
            agg_client=DummyAggClient() if client is None else client,
            data=data,
            categorical_vars=categorical,
            numerical_vars=numerical,
        )
        is None
    )
    return model


def transform(model, data, categorical=None):
    categorical = [] if categorical is None else categorical
    return model.transform(
        data,
        categorical_vars=categorical,
        numerical_vars=[name for name in data if name not in categorical],
    )


def fit_parts(parts, **options):
    coordinator = AggregationCoordinator(len(parts))

    def run(i, data):
        try:
            return fit(
                data,
                client=SimulatedAggClient(worker_id=i, coordinator=coordinator),
                **options,
            )
        except Exception as exc:
            coordinator.abort(exc)
            raise

    with ThreadPoolExecutor(max_workers=len(parts)) as executor:
        futures = [executor.submit(run, i, data) for i, data in enumerate(parts)]
        return [future.result(timeout=30) for future in futures]


@pytest.mark.parametrize("strategy", ["mean", "median", "constant"])
def test_reference_and_empty_participants(strategy):
    data = pd.DataFrame(
        {
            "x": [1.0, np.nan, 3.0, 5.0, 7.0, 9.0],
            "y": [2.0, 4.0, np.nan, 8.0, 10.0, 12.0],
        }
    )
    reference = ReferenceImputer(strategy=strategy, keep_empty_features=True).fit(data)
    parts = [data.iloc[:0], data.iloc[:2], data.iloc[2:]]
    for model in fit_parts(parts, strategy=strategy):
        np.testing.assert_allclose(
            np.asarray(model.statistics_, dtype=float), reference.statistics_
        )
        np.testing.assert_allclose(transform(model, data), reference.transform(data))
        assert transform(model, data.iloc[:0]).shape == (0, 2)


def test_uneven_participants_use_pooled_mean_not_average_of_site_means():
    left = pd.DataFrame({"x": [0.0, np.nan]})
    right = pd.DataFrame({"x": [10.0] * 9})
    for model in fit_parts([left, right]):
        assert model.statistics_[0] == 9.0


def test_median_large_offset_and_small_spread():
    data = pd.DataFrame({"x": 1e12 + np.arange(31) * 0.001})
    for model in fit_parts(
        [data.iloc[:0], data.iloc[:7], data.iloc[7:]], strategy="median"
    ):
        assert model.statistics_[0] == np.median(data["x"])
        assert model.median_cdf_.shape == (1,)


def test_even_sample_median_estimate_is_within_the_valid_median_interval():
    model = fit(pd.DataFrame({"x": [1.0, np.nan, 3.0]}), strategy="median")
    assert 1.0 <= model.statistics_[0] <= 3.0
    assert model.median_cdf_[0] == 0.5


@pytest.mark.parametrize("strategy", ["mean", "median", "most_frequent"])
def test_globally_unobserved_features_fail_but_local_missing_values_are_allowed(
    strategy,
):
    categorical = ["x"] if strategy == "most_frequent" else []
    options = {"categories": {"x": ["A", "B"]}} if categorical else {}
    missing = pd.DataFrame({"x": [np.nan, np.nan]})
    with pytest.raises(FedObservationError):
        fit_parts(
            [missing, missing.iloc[:0]],
            strategy=strategy,
            categorical=categorical,
            **options,
        )
    populated = pd.DataFrame({"x": ["A", "B", "A"] if categorical else [1.0, 2.0, 3.0]})
    for model in fit_parts(
        [missing, populated], strategy=strategy, categorical=categorical, **options
    ):
        assert not pd.isna(transform(model, missing, categorical)).any()


def test_mixed_constant_fill_defaults_numeric_to_zero_and_preserves_input():
    data = pd.DataFrame(
        {"x": pd.Series([1, pd.NA, 3], dtype="Int64"), "c": ["F", None, "M"]}
    )
    original = data.copy(deep=True)
    model = fit(
        data,
        strategy="constant",
        categorical=["c"],
        categories={"c": ["F", "M"]},
        fill_values={"c": "F"},
    )
    actual = transform(model, data, ["c"])
    assert model.get_feature_names_out(
        categorical_vars=["c"], numerical_vars=["x"]
    ) == ["c", "x"]
    assert actual.tolist() == [["F", 1.0], ["F", 0.0], ["M", 3.0]]
    pd.testing.assert_frame_equal(data, original)


class NoCollectives(DummyAggClient):
    def sum(self, value):
        pytest.fail("Unexpected sum")

    def min(self, value):
        pytest.fail("Unexpected min")

    def max(self, value):
        pytest.fail("Unexpected max")

    def union(self, value):
        pytest.fail("Unexpected union")


def test_constant_fit_and_all_transforms_need_no_collectives():
    model = fit(
        pd.DataFrame({"x": [np.nan, np.nan]}),
        strategy="constant",
        client=NoCollectives(),
    )
    np.testing.assert_array_equal(
        transform(model, pd.DataFrame({"x": [None, 5.0]})), [[0.0], [5.0]]
    )


def test_categorical_mode_uses_only_metadata_fingerprints_and_counts():
    class Client(DummyAggClient):
        sums = []

        def sum(self, value):
            self.sums.append(np.asarray(value).copy())
            return super().sum(value)

        def union(self, value):
            pytest.fail("Observation unions are forbidden")

    data = pd.DataFrame({"c": ["B", "A", None, "B"]})
    client = Client()
    model = fit(
        data,
        strategy="most_frequent",
        client=client,
        categorical=["c"],
        categories={"c": ["A", "B"]},
    )
    assert len(client.sums) == 1
    np.testing.assert_array_equal(client.sums[0], [1.0, 2.0])
    assert transform(model, data, ["c"]).ravel().tolist() == ["B", "A", "B", "B"]


@pytest.mark.parametrize(
    "vocabulary,observations",
    [
        (["1.37", "X"], [1.37, "X"]),
        ([1.37, 2.0], ["1.37", 2.0]),
        ([1, 2], [True, 2]),
        (["A", "B"], ["A", "unknown"]),
    ],
)
def test_typed_vocabulary_rejects_unknown_or_mixed_type_observations(
    vocabulary, observations
):
    with pytest.raises(FedValueError) as caught:
        fit(
            pd.DataFrame({"c": observations}),
            strategy="most_frequent",
            categorical=["c"],
            categories={"c": vocabulary},
        )
    assert caught.value.reason is FedErrorReason.IMPUTER_UNKNOWN_CATEGORY


@pytest.mark.parametrize("vocabulary", [["1.37", "X"], [1.37, 2.0], [1, 2]])
def test_legitimate_text_and_numerical_category_codes(vocabulary):
    data = pd.DataFrame({"c": [vocabulary[0], None, vocabulary[0], vocabulary[1]]})
    model = fit(
        data, strategy="most_frequent", categorical=["c"], categories={"c": vocabulary}
    )
    assert transform(model, data, ["c"])[1, 0] == vocabulary[0]


def test_ties_follow_approved_order_and_differing_orders_are_rejected():
    data = pd.DataFrame({"c": ["A", "B", None]})
    model = fit(
        data, strategy="most_frequent", categorical=["c"], categories={"c": ["B", "A"]}
    )
    assert model.statistics_[0] == "B"

    class Mismatch(DummyAggClient):
        def max(self, value):
            return np.asarray(value) + 1

    with pytest.raises(FedValueError) as caught:
        fit(
            data,
            strategy="most_frequent",
            categorical=["c"],
            categories={"c": ["A", "B"]},
            client=Mismatch(),
        )
    assert caught.value.reason is FedErrorReason.IMPUTER_CONFIGURATION_MISMATCH


@pytest.mark.parametrize(
    "categories",
    [None, {}, {"c": []}, {"c": ["A", "A"]}, {"c": [float("inf")]}, {"c": [None]}],
)
def test_mode_requires_complete_approved_vocabulary(categories):
    with pytest.raises(FedValueError):
        fit(
            pd.DataFrame({"c": ["A"]}),
            strategy="most_frequent",
            categorical=["c"],
            categories=categories,
        )


@pytest.mark.parametrize(
    "strategy,categorical", [("mean", ["x"]), ("median", ["x"]), ("most_frequent", [])]
)
def test_strategy_and_feature_type_contract(strategy, categorical):
    with pytest.raises(FedValueError) as caught:
        fit(pd.DataFrame({"x": [1.0, 2.0]}), strategy=strategy, categorical=categorical)
    assert caught.value.reason is FedErrorReason.IMPUTER_STRATEGY_FEATURES_INVALID


@pytest.mark.parametrize(
    "fills", [{"unknown": 0}, {"x": np.inf}, {"x": "0"}, {"x": True}, {"x": {}}, []]
)
def test_invalid_constant_configuration_rejected(fills):
    with pytest.raises(FedValueError):
        fit(pd.DataFrame({"x": [None]}), strategy="constant", fill_values=fills)


def test_lifecycle_and_failed_refit_preserve_complete_state():
    data = pd.DataFrame({"x": pd.Series([1, pd.NA, 3], dtype="Int64")})
    model = fit(data)
    assert isinstance(model, Transformer)
    assert not hasattr(model, "recipe_") and not hasattr(model, "from_recipe")
    original = model.statistics_.copy()
    with pytest.raises(FedObservationError):
        fit(pd.DataFrame({"new": [np.nan]}), model=model)
    assert model.feature_names_in_ == ["x"]
    np.testing.assert_array_equal(model.statistics_, original)
    np.testing.assert_allclose(
        transform(model, pd.DataFrame({"x": [None, 10.0]})), [[2.0], [10.0]]
    )
    with pytest.raises(FedStateError):
        transform(SimpleImputer(), data)


@pytest.mark.parametrize("state", [None, [], [[1.0]], [np.inf], ["bad"]])
def test_invalid_fitted_statistics_are_rejected(state):
    model = fit(pd.DataFrame({"x": [1.0, 2.0]}))
    model.statistics_ = state
    with pytest.raises(FedStateError):
        transform(model, pd.DataFrame({"x": [None]}))


def test_native_column_composition_uses_numerical_imputer():
    data = pd.DataFrame({"x": [1.0, np.nan, 3.0], "y": [2.0, 4.0, 6.0]})
    composition = ColumnTransformer(
        [("imputed", SimpleImputer(), ["x"])], remainder="passthrough"
    )
    composition.fit(
        agg_client=DummyAggClient(),
        data=data,
        categorical_vars=[],
        numerical_vars=["x", "y"],
    )
    np.testing.assert_allclose(
        composition.transform(data, categorical_vars=[], numerical_vars=["x", "y"]),
        [[1.0, 2.0], [2.0, 4.0], [3.0, 6.0]],
    )


def test_different_site_value_types_are_rejected_without_hanging():
    with pytest.raises(FedValueError) as caught:
        fit_parts(
            [pd.DataFrame({"c": [1.37]}), pd.DataFrame({"c": ["1.37"]})],
            strategy="most_frequent",
            categorical=["c"],
            categories={"c": ["1.37"]},
        )
    assert caught.value.reason is FedErrorReason.IMPUTER_UNKNOWN_CATEGORY


def test_transform_uses_fitted_vocabulary_and_rejects_unknown_new_values():
    model = fit(
        pd.DataFrame({"c": ["A", "B", None]}),
        strategy="most_frequent",
        categorical=["c"],
        categories={"c": ["A", "B"]},
    )
    model.categories = {"c": ["different"]}
    with pytest.raises(FedValueError):
        transform(model, pd.DataFrame({"c": ["unknown"]}), ["c"])
    model.statistics_ = ["not_approved"]
    with pytest.raises(FedStateError):
        transform(model, pd.DataFrame({"c": [None]}), ["c"])


def test_overflowed_statistics_fail_without_publishing_fitted_state():
    model = SimpleImputer()
    with np.errstate(over="ignore", invalid="ignore"):
        with pytest.raises(FedValueError) as caught:
            fit(pd.DataFrame({"x": [1e308, 1e308]}), model=model)
    assert caught.value.reason is FedErrorReason.IMPUTER_STATISTICS_INVALID
    assert not hasattr(model, "feature_names_in_")


def test_multiple_vocabularies_use_aligned_segmented_counts_and_native_group_order():
    data = pd.DataFrame({"c": ["A", None, "B", "B"], "d": [1.0, np.nan, 2.0, 2.0]})
    for model in fit_parts(
        [data.iloc[:0], data.iloc[:1], data.iloc[1:]],
        strategy="most_frequent",
        categorical=["d", "c"],
        categories={"c": ["A", "B"], "d": [1, 2, 3]},
    ):
        assert model.get_feature_names_out(
            categorical_vars=["d", "c"], numerical_vars=[]
        ) == ["d", "c"]
        assert transform(model, data, ["d", "c"]).tolist() == [
            [1.0, "A"],
            [2, "B"],
            [2.0, "B"],
            [2.0, "B"],
        ]
