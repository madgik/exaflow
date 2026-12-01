"""Fitted-object lifecycle, pooled mathematics and native composition."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import pytest
from sklearn.preprocessing import StandardScaler as ReferenceScaler

import exaflow.algorithms.fedloom as fedloom
import exaflow.algorithms.fedloom.feature_engineering as feature_engineering
from exaflow.algorithms.fedloom import StandardScaler
from exaflow.algorithms.fedloom.compose import ColumnTransformer
from exaflow.algorithms.fedloom.exceptions import FedErrorReason
from exaflow.algorithms.fedloom.exceptions import FedObservationError
from exaflow.algorithms.fedloom.exceptions import FedStateError
from exaflow.algorithms.fedloom.exceptions import FedTypeError
from exaflow.algorithms.fedloom.exceptions import FedValueError
from exaflow.algorithms.fedloom.linear_model import OLS
from exaflow.algorithms.fedloom.pipeline import Pipeline
from exaflow.algorithms.fedloom.utils.interfaces import Transformer
from tests.standalone_tests.fedloom.utils.dummy_agg_client import DummyAggClient
from tests.standalone_tests.fedloom.utils.simulated_agg_client import (
    AggregationCoordinator,
)
from tests.standalone_tests.fedloom.utils.simulated_agg_client import SimulatedAggClient


def fit(data, model=None, client=None):
    model = model if model is not None else StandardScaler()
    model.fit(
        agg_client=client if client is not None else DummyAggClient(),
        data=data,
        categorical_vars=[],
        numerical_vars=list(data.columns),
    )
    return model


def transform(model, data):
    return model.transform(data, categorical_vars=[], numerical_vars=list(data.columns))


def fit_partitions(parts):
    coordinator = AggregationCoordinator(len(parts))

    def fit_one(item):
        worker_id, part = item
        try:
            return fit(
                part,
                client=SimulatedAggClient(worker_id=worker_id, coordinator=coordinator),
            )
        except Exception as exc:
            coordinator.abort(exc)
            raise

    with ThreadPoolExecutor(max_workers=len(parts)) as executor:
        futures = [executor.submit(fit_one, item) for item in enumerate(parts)]
        return [future.result(timeout=30) for future in futures]


def test_canonical_fedloom_exports_without_legacy_aliases():
    assert fedloom.StandardScaler is StandardScaler
    assert feature_engineering.StandardScaler is StandardScaler
    assert StandardScaler.__module__ == (
        "exaflow.algorithms.fedloom.feature_engineering.standard_scaler"
    )
    assert not hasattr(fedloom, "FederatedStandardScaler")
    assert not hasattr(feature_engineering, "FederatedStandardScaler")


def test_fit_returns_none_and_transform_does_not_refit():
    class CountingClient(DummyAggClient):
        calls = 0

        def sum(self, value):
            self.calls += 1
            return super().sum(value)

    data = pd.DataFrame({"x": [1.0, 3.0, 5.0]})
    original = data.copy(deep=True)
    client = CountingClient()
    model = StandardScaler()
    assert (
        model.fit(
            agg_client=client, data=data, categorical_vars=[], numerical_vars=["x"]
        )
        is None
    )
    assert client.calls == 3
    assert isinstance(model, Transformer)
    assert not hasattr(model, "recipe_")
    assert not hasattr(model, "from_recipe")
    mean, scale = model.mean_.copy(), model.scale_.copy()
    new = pd.DataFrame({"x": [9.0, np.nan, 15.0]})
    np.testing.assert_allclose(
        transform(model, new),
        ReferenceScaler().fit(data).transform(new),
        equal_nan=True,
    )
    np.testing.assert_array_equal(model.mean_, mean)
    np.testing.assert_array_equal(model.scale_, scale)
    assert client.calls == 3
    pd.testing.assert_frame_equal(data, original)


def test_uneven_partitions_use_global_two_pass_statistics():
    data = pd.DataFrame({"x": [1e12, 1e12 + 1, 1e12 + 2], "y": [1, np.nan, 9]})
    parts = [data.iloc[:2], data.iloc[2:]]
    models = fit_partitions(parts)
    reference = ReferenceScaler().fit(data)
    for model in models:
        np.testing.assert_allclose(model.mean_, reference.mean_)
        np.testing.assert_allclose(model.scale_, reference.scale_)
        np.testing.assert_allclose(
            transform(model, data),
            reference.transform(data),
            rtol=1e-10,
            atol=1e-8,
            equal_nan=True,
        )


def test_all_missing_local_feature_uses_other_sites_statistics():
    left = pd.DataFrame({"x": [np.nan, np.nan], "y": [1.0, np.nan]})
    right = pd.DataFrame({"x": [2.0, 4.0, 6.0], "y": [3.0, 5.0, 7.0]})
    pooled = pd.concat([left, right], ignore_index=True)
    reference = ReferenceScaler().fit(pooled)
    for model in fit_partitions([left, right]):
        np.testing.assert_allclose(model.mean_, reference.mean_)
        np.testing.assert_allclose(model.scale_, reference.scale_)
        np.testing.assert_allclose(
            transform(model, pooled), reference.transform(pooled), equal_nan=True
        )
        assert np.isnan(transform(model, left)[:, 0]).all()


def test_empty_sites_contribute_neutral_statistics():
    empty = pd.DataFrame({"x": pd.Series(dtype=float)})
    populated = pd.DataFrame({"x": [1.0, 3.0, 5.0]})
    models = fit_partitions([empty, populated, empty.copy()])
    reference = ReferenceScaler().fit(populated)
    for model in models:
        np.testing.assert_allclose(model.mean_, reference.mean_)
        np.testing.assert_allclose(model.scale_, reference.scale_)
        assert transform(model, empty).shape == (0, 1)
        np.testing.assert_allclose(
            transform(model, populated), reference.transform(populated)
        )


def test_globally_empty_population_is_still_rejected():
    empty = pd.DataFrame({"x": pd.Series(dtype=float)})
    with pytest.raises(FedObservationError, match="no valid observations") as caught:
        fit_partitions([empty, empty.copy()])
    assert caught.value.reason is FedErrorReason.NUMERICAL_FEATURE_OBSERVATIONS_REQUIRED


@pytest.mark.parametrize("values", [[0.1, 0.1, 0.1], [1e-17, 2e-17, 3e-17]])
def test_constant_and_tiny_magnitude_features_match_reference(values):
    data = pd.DataFrame({"x": values})
    np.testing.assert_allclose(
        transform(fit(data), data), ReferenceScaler().fit_transform(data), atol=1e-14
    )


@pytest.mark.parametrize("partitioned", [False, True])
@pytest.mark.filterwarnings("ignore:overflow encountered in square:RuntimeWarning")
def test_overflowed_variance_is_rejected_before_unit_scale_fallback(partitioned):
    data = pd.DataFrame({"x": [-1e155, 1e155], "ordinary": [1.0, 3.0]})
    with np.errstate(over="ignore", invalid="ignore"):
        with pytest.raises(FedValueError) as caught:
            if partitioned:
                fit_partitions([data.iloc[:1], data.iloc[1:]])
            else:
                fit(data)
    assert caught.value.reason is FedErrorReason.STANDARD_SCALER_STATISTICS_INVALID


@pytest.mark.parametrize("attribute", ["mean_", "scale_"])
@pytest.mark.parametrize("value", [["bad"], [[1.0], [2.0, 3.0]]])
def test_nonnumeric_fitted_parameters_are_state_errors_with_cause(attribute, value):
    data = pd.DataFrame({"x": [1.0, 2.0, 3.0]})
    model = fit(data)
    setattr(model, attribute, value)
    with pytest.raises(FedStateError) as caught:
        transform(model, data)
    assert (
        caught.value.reason is FedErrorReason.STANDARD_SCALER_FITTED_PARAMETERS_INVALID
    )
    assert isinstance(caught.value.__cause__, FedValueError)
    assert caught.value.__cause__.reason is FedErrorReason.NUMERIC_VALUES_REQUIRED


def test_overflowed_refit_preserves_the_previous_fitted_state():
    model = fit(pd.DataFrame({"x": [1.0, 3.0]}))
    mean, scale = model.mean_.copy(), model.scale_.copy()
    with np.errstate(over="ignore", invalid="ignore"):
        with pytest.raises(FedValueError) as caught:
            fit(pd.DataFrame({"different": [-1e155, 1e155]}), model)
    assert caught.value.reason is FedErrorReason.STANDARD_SCALER_STATISTICS_INVALID
    np.testing.assert_array_equal(model.mean_, mean)
    np.testing.assert_array_equal(model.scale_, scale)
    assert model.feature_names_in_ == ["x"]
    np.testing.assert_allclose(transform(model, pd.DataFrame({"x": [3.0]})), [[1.0]])


@pytest.mark.parametrize(
    "error",
    [
        FedValueError(FedErrorReason.NUMERICAL_INPUT_INFINITE),
        RuntimeError("Unexpected conversion failure"),
    ],
)
def test_fitted_conversion_does_not_reclassify_unrelated_errors(monkeypatch, error):
    data = pd.DataFrame({"x": [1.0, 2.0, 3.0]})
    model = fit(data)

    def fail_conversion(*args, **kwargs):
        raise error

    monkeypatch.setattr(
        "exaflow.algorithms.fedloom.feature_engineering.standard_scaler.as_numeric_array",
        fail_conversion,
    )
    with pytest.raises(type(error)) as caught:
        transform(model, data)
    assert caught.value is error


def test_many_constant_rows_and_sites():
    data = pd.DataFrame(np.tile(np.linspace(0.01, 100, 200), (10000, 1)))
    data.columns = [f"x{i}" for i in range(200)]
    models = fit_partitions(
        [data.iloc[i : i + 1000] for i in range(0, len(data), 1000)]
    )
    for model in models:
        np.testing.assert_array_equal(model.scale_, np.ones(200))
        np.testing.assert_allclose(transform(model, data.iloc[:1]), 0, atol=1e-10)


def test_fit_transform_and_nan_preservation():
    train = pd.DataFrame({"x": [1.0, np.nan, 5.0], "y": [2.0, 4.0, 8.0]})
    original = train.copy(deep=True)
    model = StandardScaler()
    result = model.fit_transform(
        agg_client=DummyAggClient(),
        data=train,
        categorical_vars=[],
        numerical_vars=list(train),
    )
    np.testing.assert_allclose(result, transform(fit(train), train), equal_nan=True)
    assert result.shape == train.shape
    assert np.isnan(result[1, 0])
    pd.testing.assert_frame_equal(train, original)


@pytest.mark.parametrize("nullable_dtype", ["Int64", "Float64"])
@pytest.mark.parametrize("partitioned", [False, True])
def test_fit_preserves_missing_values_in_mixed_nullable_frames(
    nullable_dtype, partitioned
):
    frame = pd.DataFrame(
        {
            "x": pd.Series([1, pd.NA, 5, 7], dtype=nullable_dtype),
            "y": [2.0, 4.0, np.nan, 8.0],
        }
    )
    original = frame.copy(deep=True)
    numerical = pd.DataFrame(
        {"x": [1.0, np.nan, 5.0, 7.0], "y": [2.0, 4.0, np.nan, 8.0]}
    )
    reference = ReferenceScaler().fit(numerical)
    if partitioned:
        models = fit_partitions(
            [frame.iloc[:0], frame.iloc[1:2], frame.iloc[:1], frame.iloc[2:]]
        )
    else:
        models = [fit(frame)]
    for model in models:
        np.testing.assert_allclose(model.mean_, reference.mean_)
        np.testing.assert_allclose(model.scale_, reference.scale_)
        np.testing.assert_allclose(
            transform(model, frame), reference.transform(numerical), equal_nan=True
        )
        assert transform(model, frame.iloc[:0]).shape == (0, 2)
    pd.testing.assert_frame_equal(frame, original)


@pytest.mark.parametrize("nullable_dtype", ["Int64", "Float64"])
def test_transform_preserves_nullable_missing_values_without_refit(nullable_dtype):
    train = pd.DataFrame({"x": [1.0, 3.0, 5.0], "y": [2.0, 4.0, 8.0]})
    model = fit(train)
    mean, scale = model.mean_.copy(), model.scale_.copy()
    new = pd.DataFrame(
        {
            "x": pd.Series([7, pd.NA, 11], dtype=nullable_dtype),
            "y": [10.0, 12.0, np.nan],
        }
    )
    original = new.copy(deep=True)
    numerical = pd.DataFrame({"x": [7.0, np.nan, 11.0], "y": [10.0, 12.0, np.nan]})
    np.testing.assert_allclose(
        transform(model, new),
        ReferenceScaler().fit(train).transform(numerical),
        equal_nan=True,
    )
    np.testing.assert_array_equal(model.mean_, mean)
    np.testing.assert_array_equal(model.scale_, scale)
    pd.testing.assert_frame_equal(new, original)


@pytest.mark.parametrize("nullable_dtype", ["Int64", "Float64"])
def test_fit_transform_preserves_mixed_nullable_frames(nullable_dtype):
    frame = pd.DataFrame(
        {
            "x": pd.Series([1, pd.NA, 5], dtype=nullable_dtype),
            "y": [2.0, 4.0, np.nan],
        }
    )
    original = frame.copy(deep=True)
    actual = StandardScaler().fit_transform(
        agg_client=DummyAggClient(),
        data=frame,
        categorical_vars=[],
        numerical_vars=["x", "y"],
    )
    np.testing.assert_allclose(
        actual, [[-1.0, -1.0], [np.nan, 1.0], [1.0, np.nan]], equal_nan=True
    )
    pd.testing.assert_frame_equal(frame, original)


@pytest.mark.parametrize("phase", ["fit", "transform"])
@pytest.mark.parametrize(
    "values,reason",
    [
        ([1.0, "bad", 3.0], FedErrorReason.NUMERIC_VALUES_REQUIRED),
        ([1.0, np.inf, 3.0], FedErrorReason.NUMERICAL_INPUT_INFINITE),
    ],
)
def test_mixed_nullable_frames_still_reject_invalid_values(phase, values, reason):
    frame = pd.DataFrame({"x": pd.Series([1, pd.NA, 3], dtype="Int64"), "y": values})
    original = frame.copy(deep=True)
    model = StandardScaler()
    if phase == "transform":
        fit(pd.DataFrame({"x": [1.0, 2.0, 3.0], "y": [2.0, 4.0, 8.0]}), model)
    with pytest.raises(FedValueError) as caught:
        if phase == "fit":
            fit(frame, model)
        else:
            transform(model, frame)
    assert caught.value.reason is reason
    pd.testing.assert_frame_equal(frame, original)
    if phase == "fit":
        assert not hasattr(model, "mean_")


def test_all_missing_nullable_feature_is_rejected_only_when_fitting():
    frame = pd.DataFrame(
        {"x": pd.Series([pd.NA] * 3, dtype="Int64"), "y": [2.0, 4.0, 8.0]}
    )
    original = frame.copy(deep=True)
    model = StandardScaler()
    with pytest.raises(FedObservationError) as caught:
        fit(frame, model)
    assert caught.value.reason is FedErrorReason.NUMERICAL_FEATURE_OBSERVATIONS_REQUIRED
    assert not hasattr(model, "mean_")
    fit(pd.DataFrame({"x": [1.0, 2.0, 3.0], "y": [2.0, 4.0, 8.0]}), model)
    actual = transform(model, frame)
    assert np.isnan(actual[:, 0]).all()
    expected_y = ReferenceScaler().fit_transform(frame[["y"]])[:, 0]
    np.testing.assert_allclose(actual[:, 1], expected_y)
    pd.testing.assert_frame_equal(frame, original)


def test_unfitted_transform_rejected():
    with pytest.raises(FedStateError, match="not fitted") as caught:
        transform(StandardScaler(), pd.DataFrame({"x": [1.0]}))
    assert caught.value.reason is FedErrorReason.MODEL_NOT_FITTED


@pytest.mark.parametrize(
    "data",
    [
        pd.DataFrame({"x": [np.nan]}),
        pd.DataFrame({"x": [np.inf]}),
        pd.DataFrame({"x": ["bad"]}),
        pd.DataFrame({"x": [1.0, 2.0], "missing": [np.nan, np.nan]}),
    ],
)
def test_invalid_fit_inputs_leave_model_unfitted(data):
    model = StandardScaler()
    with pytest.raises(FedValueError):
        fit(data, model)
    assert not hasattr(model, "feature_names_in_")
    assert not hasattr(model, "mean_")


def test_nonfinite_aggregated_parameters_do_not_publish_fitted_state():
    class NonfiniteSumClient(DummyAggClient):
        calls = 0

        def sum(self, value):
            self.calls += 1
            if self.calls == 1:
                return np.array([np.inf])
            return super().sum(value)

    model = StandardScaler()
    with np.errstate(invalid="ignore", over="ignore"):
        with pytest.raises(FedValueError, match="Computed standard-scaling") as caught:
            fit(pd.DataFrame({"x": [1.0, 2.0]}), model, NonfiniteSumClient())
    assert caught.value.reason is FedErrorReason.STANDARD_SCALER_STATISTICS_INVALID
    assert not hasattr(model, "mean_")
    assert not hasattr(model, "scale_")
    assert not hasattr(model, "feature_names_in_")


@pytest.mark.parametrize(
    "attribute,value",
    [
        ("mean_", [np.nan]),
        ("mean_", [np.inf]),
        ("mean_", [[1.0]]),
        ("scale_", [0]),
        ("scale_", [-1]),
        ("scale_", [np.nan]),
        ("scale_", [np.inf]),
        ("scale_", [1, 2]),
    ],
)
def test_invalid_fitted_attributes_rejected(attribute, value):
    data = pd.DataFrame({"x": [1.0, 2.0]})
    model = fit(data)
    setattr(model, attribute, value)
    with pytest.raises(FedStateError, match="Fitted parameters") as caught:
        transform(model, data)
    assert (
        caught.value.reason is FedErrorReason.STANDARD_SCALER_FITTED_PARAMETERS_INVALID
    )


def test_schema_and_input_validation():
    data = pd.DataFrame({"x": [1.0, 2.0], "y": [3.0, 4.0]})
    model = fit(data)
    for changed in (data[["y", "x"]], data[["x"]], data.rename(columns={"x": "z"})):
        with pytest.raises(FedValueError, match="names and order"):
            transform(model, changed)
    with pytest.raises(FedValueError, match="required columns"):
        model.transform(data[["x"]], categorical_vars=[], numerical_vars=["x", "y"])
    with pytest.raises(FedTypeError, match="DataFrame"):
        model.transform(data.to_numpy(), categorical_vars=[], numerical_vars=["x", "y"])
    with pytest.raises(FedValueError, match="distinct|unique"):
        fit(pd.DataFrame([[1, 2]], columns=["x", "x"]))
    with pytest.raises(FedValueError, match="numerical variables only"):
        model.fit(
            agg_client=DummyAggClient(),
            data=data,
            categorical_vars=["x"],
            numerical_vars=["y"],
        )
    with pytest.raises(FedValueError, match="infinite"):
        transform(model, data * np.inf)


def test_refit_replaces_complete_state_and_failed_refit_does_not_mix_schemas():
    model = fit(pd.DataFrame({"x": [1.0, 3.0]}))
    with pytest.raises(FedValueError):
        fit(pd.DataFrame({"different": [np.nan]}), model)
    assert model.feature_names_in_ == ["x"]
    np.testing.assert_allclose(transform(model, pd.DataFrame({"x": [3.0]})), [[1]])
    assert (
        model.fit(
            agg_client=DummyAggClient(),
            data=pd.DataFrame({"y": [10.0, 20.0]}),
            categorical_vars=[],
            numerical_vars=["y"],
        )
        is None
    )
    assert model.feature_names_in_ == ["y"]
    np.testing.assert_allclose(model.mean_, [15])


def test_transform_selects_named_features_with_extra_columns_and_empty_rows():
    train = pd.DataFrame({"x": [1.0, 3.0], "y": [2.0, 6.0]})
    model = fit(train)
    new = pd.DataFrame({"unused": ["text"], "y": [10.0], "x": [5.0]})
    original = new.copy(deep=True)
    actual = model.transform(new, categorical_vars=[], numerical_vars=["x", "y"])
    np.testing.assert_allclose(
        actual, ReferenceScaler().fit(train).transform(new[["x", "y"]])
    )
    empty = model.transform(
        new.iloc[:0], categorical_vars=[], numerical_vars=["x", "y"]
    )
    assert empty.shape == (0, 2)
    pd.testing.assert_frame_equal(new, original)


def test_existing_pipeline_and_column_transformer_accept_scaler():
    data = pd.DataFrame({"x": [1.0, 3.0, 5.0], "keep": [2.0, 7.0, 9.0]})
    pipeline = Pipeline([("scaler", StandardScaler())])
    pipeline.fit(
        agg_client=DummyAggClient(),
        data=data,
        categorical_vars=[],
        numerical_vars=["x"],
    )
    np.testing.assert_allclose(
        pipeline.transform(data, categorical_vars=[], numerical_vars=["x"]),
        ReferenceScaler().fit_transform(data[["x"]]),
    )
    columns = ColumnTransformer(
        [("scale", StandardScaler(), ["x"])], remainder="passthrough"
    )
    columns.fit(
        agg_client=DummyAggClient(),
        data=data,
        categorical_vars=[],
        numerical_vars=["x", "keep"],
    )
    expected = np.column_stack(
        [ReferenceScaler().fit_transform(data[["x"]]), data["keep"]]
    )
    np.testing.assert_allclose(
        columns.transform(data, categorical_vars=[], numerical_vars=["x", "keep"]),
        expected,
    )


def test_existing_pipeline_passes_scaled_features_to_final_estimator():
    data = pd.DataFrame({"x": np.arange(1.0, 7.0)})
    target = np.array([7.1, 9.0, 10.9, 13.1, 15.0, 16.9])
    pipeline = Pipeline(
        [
            ("scale", StandardScaler()),
            ("model", OLS(fit_intercept=True)),
        ]
    )
    result = pipeline.fit(
        agg_client=DummyAggClient(),
        data=data,
        y=target,
        categorical_vars=[],
        numerical_vars=["x"],
    )
    scaled = ReferenceScaler().fit_transform(data)
    design = np.column_stack([np.ones(len(data)), scaled])
    expected, *_ = np.linalg.lstsq(design, target, rcond=None)
    np.testing.assert_allclose(result.params, expected)
    assert result.nobs == len(data)
