"""MaxAbsScaler pooled extrema, fitted lifecycle and numerical boundaries."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import pytest
from sklearn.preprocessing import MaxAbsScaler as ReferenceScaler

from exaflow.algorithms.fedloom.exceptions import FedErrorReason
from exaflow.algorithms.fedloom.exceptions import FedObservationError
from exaflow.algorithms.fedloom.exceptions import FedStateError
from exaflow.algorithms.fedloom.exceptions import FedValueError
from exaflow.algorithms.fedloom.feature_engineering.maxabs_scaler import MaxAbsScaler
from tests.standalone_tests.fedloom.utils.dummy_agg_client import DummyAggClient
from tests.standalone_tests.fedloom.utils.simulated_agg_client import (
    AggregationCoordinator,
)
from tests.standalone_tests.fedloom.utils.simulated_agg_client import SimulatedAggClient


def fit(frame, model=None, client=None):
    model = MaxAbsScaler() if model is None else model
    assert (
        model.fit(
            agg_client=DummyAggClient() if client is None else client,
            data=frame,
            categorical_vars=[],
            numerical_vars=list(frame.columns),
        )
        is None
    )
    return model


def transform(model, frame):
    return model.transform(
        frame, categorical_vars=[], numerical_vars=list(frame.columns)
    )


def fit_partitions(parts):
    coordinator = AggregationCoordinator(len(parts))

    def run(index, part):
        try:
            return fit(
                part,
                client=SimulatedAggClient(worker_id=index, coordinator=coordinator),
            )
        except Exception as exc:
            coordinator.abort(exc)
            raise

    with ThreadPoolExecutor(max_workers=len(parts)) as executor:
        futures = [
            executor.submit(run, index, part) for index, part in enumerate(parts)
        ]
        return [future.result(timeout=30) for future in futures]


@pytest.mark.parametrize("split", [0, 1, 4])
def test_pooled_absolute_extrema_match_reference_and_allow_empty_sites(split):
    frame = pd.DataFrame(
        {"x": [-9.0, np.nan, 3.0, 7.0], "zero": [0.0] * 4, "constant": [-4.0] * 4}
    )
    original = frame.copy(deep=True)
    reference = ReferenceScaler().fit(frame)
    for model in fit_partitions([frame.iloc[:split], frame.iloc[split:]]):
        np.testing.assert_allclose(model.max_abs_, reference.max_abs_)
        np.testing.assert_allclose(model.scale_, reference.scale_)
        np.testing.assert_allclose(
            transform(model, frame), reference.transform(frame), equal_nan=True
        )
        assert transform(model, frame.iloc[:0]).shape == (0, 3)
    pd.testing.assert_frame_equal(frame, original)


def test_missing_local_feature_is_neutral_but_globally_missing_is_rejected():
    missing = pd.DataFrame({"x": [np.nan, np.nan]})
    observed = pd.DataFrame({"x": [-6.0, 2.0]})
    for model in fit_partitions([missing, observed]):
        np.testing.assert_allclose(transform(model, observed), [[-1], [1 / 3]])
    with pytest.raises(FedObservationError) as caught:
        fit_partitions([missing, missing.copy()])
    assert caught.value.reason is FedErrorReason.NUMERICAL_FEATURE_OBSERVATIONS_REQUIRED
    with pytest.raises(FedObservationError):
        fit_partitions([missing.iloc[:0], missing.iloc[:0]])


@pytest.mark.parametrize("dtype", ["Int64", "Float64"])
def test_mixed_nullable_frame_preserves_missing_values(dtype):
    frame = pd.DataFrame(
        {"x": pd.Series([-5, pd.NA, 1], dtype=dtype), "y": [2.0, 4.0, 8.0]}
    )
    original = frame.copy(deep=True)
    expected = ReferenceScaler().fit_transform(
        frame.to_numpy(dtype=float, na_value=np.nan)
    )
    model = fit(frame)
    np.testing.assert_allclose(transform(model, frame), expected, equal_nan=True)
    np.testing.assert_allclose(
        model.fit_transform(
            agg_client=DummyAggClient(),
            data=frame,
            categorical_vars=[],
            numerical_vars=list(frame),
        ),
        expected,
        equal_nan=True,
    )
    pd.testing.assert_frame_equal(frame, original)


def test_transform_uses_fitted_maximum_without_refit_or_aggregation():
    class Client(DummyAggClient):
        calls = 0

        def max(self, value):
            self.calls += 1
            return super().max(value)

    client = Client()
    model = fit(pd.DataFrame({"x": [-4.0, 2.0]}), client=client)
    assert client.calls == 1
    np.testing.assert_allclose(
        transform(model, pd.DataFrame({"x": [-8.0, 12.0, np.nan]})),
        [[-2], [3], [np.nan]],
        equal_nan=True,
    )
    assert client.calls == 1
    assert not hasattr(model, "recipe_")
    assert not hasattr(model, "from_recipe")


def test_tiny_nonzero_maximum_is_not_silently_treated_as_zero():
    frame = pd.DataFrame({"x": [-1e-17, 0, 2e-17]})
    np.testing.assert_allclose(transform(fit(frame), frame), [[-0.5], [0], [1]])


def test_unfitted_and_schema_checks_use_existing_contract():
    frame = pd.DataFrame({"x": [1.0, 2.0]})
    with pytest.raises(FedStateError):
        transform(MaxAbsScaler(), frame)
    with pytest.raises(FedValueError):
        transform(fit(frame), frame.rename(columns={"x": "other"}))


@pytest.mark.parametrize(
    "attribute,value",
    [
        ("max_abs_", [np.nan]),
        ("max_abs_", [-1]),
        ("scale_", [0]),
        ("scale_", ["bad"]),
        ("scale_", [1, 2]),
    ],
)
def test_invalid_fitted_state_is_rejected(attribute, value):
    frame = pd.DataFrame({"x": [0.0, 2.0]})
    model = fit(frame)
    setattr(model, attribute, value)
    with pytest.raises(FedStateError):
        transform(model, frame)


@pytest.mark.parametrize("phase", ["fit", "transform"])
@pytest.mark.parametrize("values", [[np.inf, 1.0], ["bad", 1.0]])
def test_invalid_actual_values_are_rejected(phase, values):
    with pytest.raises(FedValueError):
        if phase == "fit":
            fit(pd.DataFrame({"x": values}))
        else:
            transform(fit(pd.DataFrame({"x": [0.0, 2.0]})), pd.DataFrame({"x": values}))


def test_failed_refit_preserves_previous_complete_state():
    frame = pd.DataFrame({"x": [-4.0, 2.0]})
    model = fit(frame)
    with pytest.raises(FedObservationError):
        fit(pd.DataFrame({"other": [np.nan]}), model)
    np.testing.assert_allclose(transform(model, frame), [[-1], [0.5]])
    fit(pd.DataFrame({"other": [2.0, 8.0]}), model)
    assert model.feature_names_in_ == ["other"]
    np.testing.assert_allclose(model.max_abs_, [8])


def test_all_missing_new_data_is_allowed_after_a_valid_fit():
    model = fit(pd.DataFrame({"x": [-2.0, 4.0]}))
    assert np.isnan(transform(model, pd.DataFrame({"x": [np.nan]}))).all()


def test_transform_overflow_is_not_returned_as_a_successful_result():
    model = fit(pd.DataFrame({"x": [0.0, 1e-200]}))
    with pytest.raises(FedValueError):
        transform(model, pd.DataFrame({"x": [1e200]}))
