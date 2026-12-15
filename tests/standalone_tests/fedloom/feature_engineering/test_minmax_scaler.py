"""Pooled extrema, fitted lifecycle and numerical limits for MinMaxScaler."""

from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
from decimal import localcontext

import numpy as np
import pandas as pd
import pytest
from sklearn.preprocessing import MinMaxScaler as ReferenceScaler

from exaflow.algorithms.fedloom.exceptions import FedErrorReason
from exaflow.algorithms.fedloom.exceptions import FedObservationError
from exaflow.algorithms.fedloom.exceptions import FedStateError
from exaflow.algorithms.fedloom.exceptions import FedValueError
from exaflow.algorithms.fedloom.feature_engineering.minmax_scaler import MinMaxScaler
from tests.standalone_tests.fedloom.utils.dummy_agg_client import DummyAggClient
from tests.standalone_tests.fedloom.utils.simulated_agg_client import (
    AggregationCoordinator,
)
from tests.standalone_tests.fedloom.utils.simulated_agg_client import SimulatedAggClient


def fit(frame, model=None, client=None):
    model = MinMaxScaler() if model is None else model
    result = model.fit(
        agg_client=DummyAggClient() if client is None else client,
        data=frame,
        categorical_vars=[],
        numerical_vars=list(frame.columns),
    )
    assert result is None
    return model


def transform(model, frame):
    return model.transform(
        frame, categorical_vars=[], numerical_vars=list(frame.columns)
    )


def fit_partitions(parts, feature_range=(0, 1)):
    coordinator = AggregationCoordinator(len(parts))

    def run(index, part):
        try:
            return fit(
                part,
                MinMaxScaler(feature_range),
                SimulatedAggClient(worker_id=index, coordinator=coordinator),
            )
        except Exception as exc:
            coordinator.abort(exc)
            raise

    with ThreadPoolExecutor(max_workers=len(parts)) as executor:
        futures = [
            executor.submit(run, index, part) for index, part in enumerate(parts)
        ]
        return [future.result(timeout=30) for future in futures]


@pytest.mark.parametrize("feature_range", [(0, 1), (-2, 3)])
@pytest.mark.parametrize("split", [0, 1, 4])
def test_pooled_extrema_match_reference_and_allow_empty_sites(feature_range, split):
    frame = pd.DataFrame({"x": [-5.0, np.nan, 3.0, 7.0], "y": [4.0] * 4})
    original = frame.copy(deep=True)
    reference = ReferenceScaler(feature_range).fit(frame)
    for model in fit_partitions(
        [frame.iloc[:split], frame.iloc[split:]], feature_range
    ):
        np.testing.assert_allclose(model.data_min_, reference.data_min_)
        np.testing.assert_allclose(model.data_max_, reference.data_max_)
        np.testing.assert_allclose(
            transform(model, frame), reference.transform(frame), equal_nan=True
        )
        assert transform(model, frame.iloc[:0]).shape == (0, 2)
    pd.testing.assert_frame_equal(frame, original)


def test_missing_local_feature_is_neutral_but_globally_missing_is_rejected():
    empty = pd.DataFrame({"x": [np.nan, np.nan]})
    observed = pd.DataFrame({"x": [2.0, 6.0]})
    for model in fit_partitions([empty, observed]):
        np.testing.assert_allclose(transform(model, observed), [[0], [1]])
    with pytest.raises(FedObservationError) as caught:
        fit_partitions([empty, empty.copy()])
    assert caught.value.reason is FedErrorReason.NUMERICAL_FEATURE_OBSERVATIONS_REQUIRED


@pytest.mark.parametrize("dtype", ["Int64", "Float64"])
def test_mixed_nullable_frame_preserves_missing_values(dtype):
    frame = pd.DataFrame(
        {"x": pd.Series([1, pd.NA, 5], dtype=dtype), "y": [2.0, 4.0, 8.0]}
    )
    original = frame.copy(deep=True)
    model = fit(frame)
    expected = ReferenceScaler().fit_transform(
        frame.to_numpy(dtype=float, na_value=np.nan)
    )
    np.testing.assert_allclose(transform(model, frame), expected, equal_nan=True)
    np.testing.assert_allclose(
        model.fit_transform(
            agg_client=DummyAggClient(),
            data=frame,
            categorical_vars=[],
            numerical_vars=["x", "y"],
        ),
        expected,
        equal_nan=True,
    )
    pd.testing.assert_frame_equal(frame, original)


def test_transform_uses_fitted_extrema_on_new_data_without_aggregation():
    class Client(DummyAggClient):
        calls = 0

        def min(self, value):
            self.calls += 1
            return super().min(value)

        def max(self, value):
            self.calls += 1
            return super().max(value)

    client = Client()
    model = fit(pd.DataFrame({"x": [2.0, 6.0]}), client=client)
    assert client.calls == 2
    np.testing.assert_allclose(
        transform(model, pd.DataFrame({"x": [-2.0, 10.0, np.nan]})),
        [[-1], [2], [np.nan]],
        equal_nan=True,
    )
    assert client.calls == 2
    assert not hasattr(model, "recipe_")
    assert not hasattr(model, "from_recipe")


def test_tiny_nonzero_range_is_not_silently_treated_as_constant():
    frame = pd.DataFrame({"x": [1e-17, 2e-17, 3e-17]})
    np.testing.assert_allclose(transform(fit(frame), frame), [[0], [0.5], [1]])


def test_large_offset_keeps_representable_variation():
    frame = pd.DataFrame({"x": [1e12, 1e12 + 1, 1e12 + 2]})
    np.testing.assert_allclose(transform(fit(frame), frame), [[0], [0.5], [1]])


@pytest.mark.parametrize(
    "feature_range", [(-1e20, -1), (-1e20, 1), (1, 1e20), (-1, 1e20)]
)
@pytest.mark.parametrize("split", [0, 1, 3])
def test_requested_endpoints_survive_asymmetric_ranges_and_partitioning(
    feature_range, split
):
    frame = pd.DataFrame(
        {
            "x": [0.0, 1.0, np.nan],
            "offset": [1e12, 1e12 + 2, np.nan],
            "constant": [5.0, 5.0, np.nan],
        }
    )
    lower, upper = feature_range
    original = frame.copy(deep=True)
    for model in fit_partitions(
        [frame.iloc[:split], frame.iloc[split:]], feature_range
    ):
        result = transform(model, frame)
        np.testing.assert_array_equal(result[:2, :2], [[lower, lower], [upper, upper]])
        np.testing.assert_array_equal(result[:2, 2], [lower, lower])
        assert np.isnan(result[2]).all()
    pd.testing.assert_frame_equal(frame, original)


@pytest.mark.parametrize("feature_range", [(-1e20, -1), (1, 1e20), (-2, 3)])
def test_endpoint_anchoring_preserves_affine_extrapolation(feature_range):
    model = fit(pd.DataFrame({"x": [0.0, 1.0]}), MinMaxScaler(feature_range))
    values = [
        -0.25,
        0.0,
        np.nextafter(0.0, 1.0),
        0.25,
        0.5,
        0.75,
        np.nextafter(1.0, 0.0),
        1.0,
        1.25,
    ]
    with localcontext() as context:
        context.prec = 80
        lower, upper = [Decimal.from_float(float(value)) for value in feature_range]
        expected = [
            float(lower + Decimal.from_float(value) * (upper - lower))
            for value in values
        ]
    np.testing.assert_allclose(
        transform(model, pd.DataFrame({"x": values}))[:, 0],
        expected,
        rtol=2e-15,
        atol=0,
    )


def test_constant_feature_keeps_unit_denominator_on_new_data():
    model = fit(pd.DataFrame({"x": [4.0, 4.0]}), MinMaxScaler((-2, 3)))
    np.testing.assert_allclose(
        transform(model, pd.DataFrame({"x": [-1.0, 4.0, 5.0, 10.0, np.nan]})),
        [[-27], [-2], [3], [28], [np.nan]],
        equal_nan=True,
    )


def test_extrapolation_does_not_overflow_only_because_of_the_farther_endpoint():
    model = fit(pd.DataFrame({"left": [-1e308, 0.0], "right": [0.0, 1e308]}))
    np.testing.assert_allclose(
        transform(model, pd.DataFrame({"left": [1e308], "right": [-1e308]})),
        [[2.0, -1.0]],
    )


def test_globally_empty_fit_and_missing_new_data_have_different_requirements():
    empty = pd.DataFrame({"x": pd.Series(dtype=float)})
    with pytest.raises(FedObservationError):
        fit_partitions([empty, empty.copy()])
    model = fit(pd.DataFrame({"x": [1.0, 3.0]}))
    assert np.isnan(transform(model, pd.DataFrame({"x": [np.nan]}))).all()


@pytest.mark.parametrize(
    "bounds", [(1, 1), (2, 1), (0,), (0, 1, 2), (0, np.inf), (np.nan, 1)]
)
def test_invalid_feature_range_is_rejected(bounds):
    with pytest.raises(FedValueError):
        MinMaxScaler(bounds)


def test_unfitted_and_schema_checks_use_existing_contract():
    frame = pd.DataFrame({"x": [1.0, 2.0]})
    with pytest.raises(FedStateError):
        transform(MinMaxScaler(), frame)
    model = fit(frame)
    with pytest.raises(FedValueError):
        transform(model, frame.rename(columns={"x": "other"}))


@pytest.mark.parametrize(
    "attribute,value",
    [
        ("data_min_", [np.nan]),
        ("data_max_", [-1.0]),
        ("scale_", [0]),
        ("scale_", ["bad"]),
        ("scale_", [1, 2]),
        ("feature_range_", [1, 0]),
    ],
)
def test_invalid_fitted_state_is_rejected(attribute, value):
    frame = pd.DataFrame({"x": [0.0, 2.0]})
    model = fit(frame)
    setattr(model, attribute, value)
    with pytest.raises(FedStateError):
        transform(model, frame)


@pytest.mark.parametrize("values", [[-1e308, 1e308], [0.0, 1e-320]])
def test_unrepresentable_fit_does_not_publish_or_overwrite_state(values):
    frame = pd.DataFrame({"x": values})
    model = MinMaxScaler()
    with pytest.raises(FedValueError):
        fit(frame, model)
    assert not hasattr(model, "feature_names_in_")
    valid = pd.DataFrame({"x": [1.0, 3.0]})
    fit(valid, model)
    with pytest.raises(FedValueError):
        fit(frame.rename(columns={"x": "other"}), model)
    np.testing.assert_allclose(transform(model, valid), [[0], [1]])


@pytest.mark.parametrize("phase", ["fit", "transform"])
@pytest.mark.parametrize("values", [[np.inf, 1.0], ["bad", 1.0]])
def test_invalid_actual_values_are_rejected(phase, values):
    frame = pd.DataFrame({"x": values})
    with pytest.raises(FedValueError):
        if phase == "fit":
            fit(frame)
        else:
            transform(fit(pd.DataFrame({"x": [0.0, 2.0]})), frame)


def test_transform_overflow_is_not_returned_as_a_successful_result():
    model = fit(pd.DataFrame({"x": [0.0, 1e-200]}))
    with pytest.raises(FedValueError):
        transform(model, pd.DataFrame({"x": [1e200]}))
