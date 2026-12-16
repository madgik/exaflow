"""Robust scaling: numerical approximation, participation and fitted lifecycle."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import pytest
from sklearn.preprocessing import RobustScaler as ReferenceScaler

from exaflow.algorithms.fedloom import RobustScaler
from exaflow.algorithms.fedloom.compose import ColumnTransformer
from exaflow.algorithms.fedloom.exceptions import FedErrorReason
from exaflow.algorithms.fedloom.exceptions import FedObservationError
from exaflow.algorithms.fedloom.exceptions import FedStateError
from exaflow.algorithms.fedloom.exceptions import FedValueError
from exaflow.algorithms.fedloom.linear_model import OLS
from exaflow.algorithms.fedloom.pipeline import Pipeline
from exaflow.algorithms.fedloom.statistics.percentile import Percentile
from exaflow.algorithms.fedloom.utils.interfaces import Transformer
from tests.standalone_tests.fedloom.utils.dummy_agg_client import DummyAggClient
from tests.standalone_tests.fedloom.utils.simulated_agg_client import (
    AggregationCoordinator,
)
from tests.standalone_tests.fedloom.utils.simulated_agg_client import SimulatedAggClient


def fit(data, model=None, client=None):
    model = RobustScaler() if model is None else model
    result = model.fit(
        agg_client=DummyAggClient() if client is None else client,
        data=data,
        categorical_vars=[],
        numerical_vars=list(data.columns),
    )
    assert result is None
    return model


def transform(model, data):
    return model.transform(data, categorical_vars=[], numerical_vars=list(data.columns))


def fit_partitions(parts):
    coordinator = AggregationCoordinator(len(parts))

    def run(worker_id, part):
        try:
            return fit(
                part,
                client=SimulatedAggClient(worker_id=worker_id, coordinator=coordinator),
            )
        except Exception as exc:
            coordinator.abort(exc)
            raise

    with ThreadPoolExecutor(max_workers=len(parts)) as executor:
        futures = [executor.submit(run, i, part) for i, part in enumerate(parts)]
        return [future.result(timeout=30) for future in futures]


def test_exports_protocol_and_no_recipe_api():
    from exaflow.algorithms.fedloom.feature_engineering import RobustScaler as Export

    assert Export is RobustScaler
    assert isinstance(RobustScaler(), Transformer)
    assert not hasattr(RobustScaler(), "recipe_")
    assert not hasattr(RobustScaler, "from_recipe")


@pytest.mark.parametrize("count", [1, 2, 4])
def test_partition_stability_and_exact_reference_on_regular_grid(count):
    data = pd.DataFrame({"x": np.arange(1001.0), "y": np.arange(1001.0) * 10 - 100})
    reference = ReferenceScaler().fit(data)
    parts = [data.iloc[index] for index in np.array_split(np.arange(len(data)), count)]
    for model in fit_partitions(parts):
        np.testing.assert_allclose(model.center_, reference.center_)
        np.testing.assert_allclose(model.scale_, reference.scale_)
        np.testing.assert_allclose(transform(model, data), reference.transform(data))
        assert model.quantiles_.shape == model.quantile_cdf_.shape == (3, 2)


@pytest.mark.parametrize("kind", ["outlier", "lognormal", "normal"])
def test_refinement_accuracy_against_independent_sample_quantiles(kind):
    rng = np.random.default_rng(42)
    values = {
        "outlier": np.r_[rng.normal(size=1999), 10000.0],
        "lognormal": rng.lognormal(sigma=2, size=2000),
        "normal": rng.normal(size=2000),
    }[kind]
    data = pd.DataFrame({"x": values})
    reference = ReferenceScaler().fit(data)
    expected = np.quantile(values, [0.25, 0.5, 0.75])
    tolerance = 0.02 * (expected[2] - expected[0])
    for model in fit_partitions([data.iloc[:23], data.iloc[23:1501], data.iloc[1501:]]):
        np.testing.assert_allclose(
            model.quantiles_[:, 0], expected, atol=tolerance, rtol=0
        )
        assert abs(model.center_[0] - reference.center_[0]) < tolerance
        assert model.scale_[0] == pytest.approx(reference.scale_[0], rel=0.03)
        for q, value in zip([0.25, 0.5, 0.75], model.quantiles_[:, 0]):
            assert abs(np.mean(values <= value) - q) < 0.003
        new = pd.DataFrame({"x": [0.0, np.nan, 1.0]})
        np.testing.assert_allclose(
            transform(model, new),
            reference.transform(new),
            atol=0.03,
            rtol=0.03,
            equal_nan=True,
        )


@pytest.mark.parametrize("partitioned", [False, True])
def test_low_outlier_does_not_erase_the_observed_iqr(partitioned):
    values = np.r_[-1e20, np.arange(1.0, 102.0)]
    data = pd.DataFrame({"x": values})
    original = data.copy(deep=True)
    expected = np.quantile(values, [0.25, 0.75], method="inverted_cdf")
    models = (
        fit_partitions([data.iloc[:0], data.iloc[:1], data.iloc[1:]])
        if partitioned
        else [fit(data)]
    )
    for model in models:
        np.testing.assert_array_equal(model.quantiles_[[0, 2], 0], expected)
        np.testing.assert_array_equal(model.scale_, [expected[1] - expected[0]])
        assert 50.0 <= model.center_[0] <= 51.0
        assert model.scale_[0] != 1.0
    pd.testing.assert_frame_equal(data, original)


@pytest.mark.parametrize("partitioned", [False, True])
@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_outlier_and_narrow_large_offset_cluster_keep_nonzero_iqr(partitioned, sign):
    values = sign * np.r_[0.0, 1e12 + np.arange(101) * 0.000125]
    data = pd.DataFrame({"x": np.r_[values, np.nan]})
    original = data.copy(deep=True)
    expected = np.quantile(values, [0.25, 0.5, 0.75], method="inverted_cdf")
    models = (
        fit_partitions([data.iloc[:0], data.iloc[-1:], data.iloc[:1], data.iloc[1:-1]])
        if partitioned
        else [fit(data)]
    )
    centralized = fit(data)
    for model in models:
        np.testing.assert_array_equal(model.quantiles_, centralized.quantiles_)
        np.testing.assert_allclose(
            model.quantiles_[:, 0], expected, atol=np.spacing(1e12), rtol=0
        )
        assert abs(model.scale_[0] - (expected[2] - expected[0])) <= np.spacing(1e12)
        assert 0 < model.scale_[0] < 0.01
        result = transform(model, data)
        assert np.isfinite(result[:-1]).all()
        assert np.isnan(result[-1]).all()
        np.testing.assert_allclose(
            np.diff(result[1:-1, 0]), np.diff(values[1:]) / model.scale_[0]
        )
    pd.testing.assert_frame_equal(data, original)


@pytest.mark.parametrize("partitioned", [False, True])
def test_unsafe_offset_for_one_feature_does_not_disable_safe_offsets(partitioned):
    data = pd.DataFrame(
        {
            "outlier": np.r_[-1e20, np.arange(1.0, 102.0)],
            "positive_offset": 1e12 + np.arange(102) * 0.001,
            "negative_offset": -1e12 + np.arange(102) * 0.001,
        }
    )
    reference = fit(data[["positive_offset", "negative_offset"]])
    models = (
        fit_partitions([data.iloc[:0], data.iloc[:1], data.iloc[1:51], data.iloc[51:]])
        if partitioned
        else [fit(data)]
    )
    for model in models:
        assert model.scale_[0] == 51.0
        np.testing.assert_array_equal(model.quantiles_[:, 1:], reference.quantiles_)
        np.testing.assert_array_equal(model.center_[1:], reference.center_)
        np.testing.assert_array_equal(model.scale_[1:], reference.scale_)


@pytest.mark.parametrize(
    "values,expected_flag",
    [
        ([0.0, 1.0, 2.0], None),
        ([10.0, 11.0, 12.0], 1.0),
        (np.r_[-1e20, np.arange(1.0, 102.0)], 0.0),
    ],
)
def test_translation_safety_uses_at_most_one_shared_flag_vector(values, expected_flag):
    class Client(DummyAggClient):
        def __init__(self):
            self.vector_minima = []

        def min(self, value):
            if np.ndim(value) == 1:
                self.vector_minima.append(np.asarray(value).copy())
            return super().min(value)

        def union(self, value):
            pytest.fail("Translation safety must not exchange observations")

    client = Client()
    fit(pd.DataFrame({"x": values}), client=client)
    assert len(client.vector_minima) == (1 if expected_flag is None else 2)
    if expected_flag is not None:
        np.testing.assert_array_equal(client.vector_minima[1], [expected_flag])


def test_empty_and_all_missing_local_features_participate_without_dropping_rows():
    populated = pd.DataFrame({"x": np.arange(101.0), "y": np.arange(101.0) + 7})
    missing = pd.DataFrame({"x": [np.nan] * 5, "y": np.arange(5.0)})
    empty = populated.iloc[:0]
    pooled = pd.concat([missing, populated], ignore_index=True)
    centralized = fit(pooled)
    for model in fit_partitions([empty, missing, populated, empty.copy()]):
        np.testing.assert_allclose(model.center_, centralized.center_)
        np.testing.assert_allclose(model.scale_, centralized.scale_)
        assert transform(model, empty).shape == (0, 2)
        np.testing.assert_allclose(
            transform(model, pooled), transform(centralized, pooled), equal_nan=True
        )


@pytest.mark.parametrize("kind", ["empty", "missing", "one_feature_missing"])
def test_globally_unobserved_feature_rejected(kind):
    data = pd.DataFrame({"x": [] if kind == "empty" else [np.nan] * 3})
    if kind == "one_feature_missing":
        data = pd.DataFrame({"x": [1.0, 2.0, 3.0], "y": [np.nan] * 3})
    with pytest.raises(FedObservationError) as caught:
        fit_partitions([data, data.iloc[:0]])
    assert caught.value.reason is FedErrorReason.NUMERICAL_FEATURE_OBSERVATIONS_REQUIRED


@pytest.mark.parametrize("values", [[7.0], [7.0] * 100, [0.0] * 80 + [1.0] * 20])
def test_zero_iqr_uses_one_including_nonconstant_tied_population(values):
    model = fit(pd.DataFrame({"x": values}))
    np.testing.assert_array_equal(model.scale_, [1.0])
    np.testing.assert_allclose(
        model.quantiles_[:, 0], np.quantile(values, [0.25, 0.5, 0.75])
    )
    np.testing.assert_allclose(
        transform(model, pd.DataFrame({"x": values}))[:, 0],
        np.array(values) - model.center_[0],
    )
    assert (model.quantile_cdf_ >= 0.75).all()


def test_tiny_nonzero_iqr_is_not_replaced_by_one():
    data = pd.DataFrame({"x": np.arange(101.0) * 1e-20})
    model = fit(data)
    assert model.scale_[0] == pytest.approx(5e-19, rel=1e-6, abs=0)
    assert np.max(np.abs(transform(model, data))) == pytest.approx(1)


def test_small_sample_empirical_quartiles_are_not_linear_interpolation():
    data = pd.DataFrame({"x": np.arange(15.0)})
    model = fit(data)
    np.testing.assert_array_equal(model.quantiles_[:, 0], [3.0, 7.0, 11.0])
    assert model.scale_[0] == 8.0
    assert ReferenceScaler().fit(data).scale_[0] == 7.0
    np.testing.assert_allclose(transform(model, data)[:, 0], (data["x"] - 7) / 8)


@pytest.mark.parametrize("partitioned", [False, True])
def test_large_offsets_with_small_spread_do_not_exhaust_histogram_resolution(
    partitioned,
):
    data = pd.DataFrame(
        {
            "x": 1e12 + np.arange(31) * 0.001,
            "y": -1e12 + np.arange(31) * 0.001,
        }
    )
    original = data.copy(deep=True)
    expected = np.quantile(
        data.to_numpy(), [0.25, 0.5, 0.75], axis=0, method="inverted_cdf"
    )
    models = (
        fit_partitions([data.iloc[:0], data.iloc[:7], data.iloc[7:]])
        if partitioned
        else [fit(data)]
    )
    for model in models:
        np.testing.assert_array_equal(model.quantiles_, expected)
        np.testing.assert_array_equal(model.center_, expected[1])
        np.testing.assert_array_equal(model.scale_, expected[2] - expected[0])
        np.testing.assert_allclose(
            transform(model, data),
            (data.to_numpy() - expected[1]) / (expected[2] - expected[0]),
        )
    pd.testing.assert_frame_equal(data, original)


@pytest.mark.parametrize("dtype", ["Int64", "Float64"])
def test_mixed_nullable_columns_keep_missing_values_and_input_unchanged(dtype):
    data = pd.DataFrame(
        {
            "x": pd.Series([1, pd.NA, 3, 4, 5], dtype=dtype),
            "y": [2.0, 4.0, np.nan, 8.0, 10.0],
        }
    )
    original = data.copy(deep=True)
    expected = data.astype(float)
    model = fit(data)
    np.testing.assert_allclose(
        transform(model, data), transform(fit(expected), expected), equal_nan=True
    )
    pd.testing.assert_frame_equal(data, original)


def test_transform_new_data_never_aggregates_or_refits():
    class Client(DummyAggClient):
        blocked = False

        def sum(self, value):
            assert not self.blocked
            return super().sum(value)

        def min(self, value):
            assert not self.blocked
            return super().min(value)

        def max(self, value):
            assert not self.blocked
            return super().max(value)

        def union(self, value):
            pytest.fail("RobustScaler must not exchange observations using union")

    client = Client()
    model = fit(pd.DataFrame({"x": np.arange(101.0)}), client=client)
    client.blocked = True
    new = pd.DataFrame({"x": [1000.0, np.nan, -1000.0]})
    original = new.copy(deep=True)
    np.testing.assert_allclose(
        transform(model, new)[:, 0], [19.0, np.nan, -21.0], equal_nan=True
    )
    assert model.center_[0] == 50.0
    pd.testing.assert_frame_equal(new, original)


def test_unfitted_operations_fail():
    with pytest.raises(FedStateError) as caught:
        transform(RobustScaler(), pd.DataFrame({"x": [1.0]}))
    assert caught.value.reason is FedErrorReason.MODEL_NOT_FITTED


@pytest.mark.parametrize("attribute", ["center_", "scale_"])
@pytest.mark.parametrize("value", [[np.nan], [np.inf], [], [[1.0]], ["bad"]])
def test_invalid_fitted_state_rejected(attribute, value):
    data = pd.DataFrame({"x": [1.0, 2.0, 3.0]})
    model = fit(data)
    setattr(model, attribute, value)
    with pytest.raises(FedStateError) as caught:
        transform(model, data)
    assert caught.value.reason is FedErrorReason.ROBUST_SCALER_FITTED_PARAMETERS_INVALID


@pytest.mark.parametrize("scale", [0.0, -1.0])
def test_nonpositive_fitted_scale_rejected(scale):
    model = fit(pd.DataFrame({"x": [1.0, 2.0, 3.0]}))
    model.scale_ = [scale]
    with pytest.raises(FedStateError):
        transform(model, pd.DataFrame({"x": [1.0]}))


@pytest.mark.parametrize(
    "values,reason",
    [
        ([np.inf], FedErrorReason.NUMERICAL_INPUT_INFINITE),
        ([np.nan], FedErrorReason.NUMERICAL_FEATURE_OBSERVATIONS_REQUIRED),
        ([-1e308, 1e308], FedErrorReason.ROBUST_SCALER_STATISTICS_INVALID),
    ],
)
def test_failed_fit_and_refit_are_atomic(values, reason):
    data = pd.DataFrame({"different": values})
    fresh = RobustScaler()
    for model in [fresh, fit(pd.DataFrame({"x": np.arange(101.0)}))]:
        with pytest.raises((FedValueError, FedObservationError)) as caught:
            fit(data, model=model)
        assert caught.value.reason is reason
        if model is fresh:
            assert not hasattr(model, "feature_names_in_")
            assert not hasattr(model, "center_")
        else:
            assert model.feature_names_in_ == ["x"]
            np.testing.assert_allclose(model.center_, [50.0])
            np.testing.assert_allclose(model.scale_, [50.0])
            assert model.quantiles_.shape == (3, 1)


def test_unrelated_percentile_errors_are_not_relabelled(monkeypatch):
    error = FedValueError(FedErrorReason.HISTOGRAM_ARRAY_DIMENSIONS_INVALID)

    def fail(*args, **kwargs):
        raise error

    monkeypatch.setattr(Percentile, "compute", fail)
    with pytest.raises(FedValueError) as caught:
        fit(pd.DataFrame({"x": [1.0, 2.0]}))
    assert caught.value is error


@pytest.mark.parametrize("names", [["y", "x"], ["x"]])
def test_feature_schema_must_match_fit(names):
    model = fit(pd.DataFrame({"x": [1.0, 2.0], "y": [3.0, 4.0]}))
    with pytest.raises(FedValueError) as caught:
        model.transform(
            pd.DataFrame({"x": [2.0], "y": [4.0]}),
            categorical_vars=[],
            numerical_vars=names,
        )
    assert caught.value.reason is FedErrorReason.TRANSFORMER_FEATURE_SCHEMA_MISMATCH


def test_native_column_transformer_uses_fitted_robust_scaler():
    data = pd.DataFrame({"x": np.arange(101.0), "keep": np.arange(101.0) + 5})
    scaler = RobustScaler()
    composite = ColumnTransformer(
        transformers=[("robust", scaler, ["x"])], remainder="passthrough"
    )
    composite.fit(
        agg_client=DummyAggClient(),
        data=data,
        categorical_vars=[],
        numerical_vars=["x", "keep"],
    )
    transformed = composite.transform(
        data, categorical_vars=[], numerical_vars=["x", "keep"]
    )
    np.testing.assert_allclose(transformed[:, 0], (data["x"] - 50) / 50)
    np.testing.assert_array_equal(transformed[:, 1], data["keep"])


def test_native_pipeline_fits_estimator_on_scaled_values():
    data = pd.DataFrame({"x": np.arange(101.0)})
    target = 2 * ((data["x"].to_numpy() - 50) / 50)
    pipeline = Pipeline([("robust", RobustScaler()), ("ols", OLS())])
    result = pipeline.fit(
        agg_client=DummyAggClient(),
        data=data,
        y=target,
        categorical_vars=[],
        numerical_vars=["x"],
    )
    transformed = pipeline.transform(data, categorical_vars=[], numerical_vars=["x"])
    np.testing.assert_allclose(result.predict(transformed), target[:, None], atol=1e-12)


@pytest.mark.parametrize("phase", ["fit", "transform"])
@pytest.mark.parametrize(
    "values,reason",
    [
        ([1.0, "bad", 3.0], FedErrorReason.NUMERIC_VALUES_REQUIRED),
        ([1.0, np.inf, 3.0], FedErrorReason.NUMERICAL_INPUT_INFINITE),
    ],
)
def test_mixed_nullable_invalid_observations_still_fail(phase, values, reason):
    data = pd.DataFrame({"x": pd.Series([1, pd.NA, 3], dtype="Int64"), "y": values})
    original = data.copy(deep=True)
    model = (
        RobustScaler()
        if phase == "fit"
        else fit(pd.DataFrame({"x": [1.0, 2.0, 3.0], "y": [4.0, 5.0, 6.0]}))
    )
    with pytest.raises(FedValueError) as caught:
        if phase == "fit":
            fit(data, model=model)
        else:
            transform(model, data)
    assert caught.value.reason is reason
    pd.testing.assert_frame_equal(data, original)


@pytest.mark.parametrize(
    "results",
    [
        [None],
        [(np.nan, 0.25), (2.0, 0.5), (3.0, 0.75)],
        [(3.0, 0.25), (2.0, 0.5), (1.0, 0.75)],
        [(-1e308, 0.25), (0.0, 0.5), (1e308, 0.75)],
        [(1.0, np.nan), (2.0, 0.5), (3.0, 0.75)],
    ],
)
def test_invalid_computed_quartiles_do_not_publish_partial_state(monkeypatch, results):
    model = fit(pd.DataFrame({"x": np.arange(101.0)}))
    old_quantiles = model.quantiles_.copy()
    iterator = iter(results)
    monkeypatch.setattr(Percentile, "compute", lambda *a, **k: next(iterator))
    with pytest.raises(FedValueError) as caught:
        fit(pd.DataFrame({"new": [1.0, 2.0, 3.0]}), model=model)
    assert caught.value.reason is FedErrorReason.ROBUST_SCALER_STATISTICS_INVALID
    assert model.feature_names_in_ == ["x"]
    np.testing.assert_array_equal(model.quantiles_, old_quantiles)


def test_fit_transform_selects_columns_and_successful_refit_replaces_schema():
    data = pd.DataFrame({"x": np.arange(101.0), "unused": ["text"] * 101})
    model = RobustScaler()
    actual = model.fit_transform(
        agg_client=DummyAggClient(),
        data=data,
        categorical_vars=[],
        numerical_vars=["x"],
    )
    np.testing.assert_allclose(actual[:, 0], (data["x"] - 50) / 50)
    fit(pd.DataFrame({"y": np.arange(101.0) + 100}), model=model)
    assert model.feature_names_in_ == ["y"]
    assert model.center_[0] == 150.0
    with pytest.raises(FedValueError):
        transform(model, data[["x"]])
