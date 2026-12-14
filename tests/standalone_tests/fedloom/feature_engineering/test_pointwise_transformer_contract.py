"""Shared contracts exercised through the three actual pointwise primitives."""

import math

import numpy as np
import pandas as pd
import pytest

import exaflow.algorithms.fedloom as fedloom
import exaflow.algorithms.fedloom.feature_engineering as feature_engineering
from exaflow.algorithms.fedloom import AsinhTransformer
from exaflow.algorithms.fedloom import Log1pTransformer
from exaflow.algorithms.fedloom import SqrtTransformer
from exaflow.algorithms.fedloom.compose import ColumnTransformer
from exaflow.algorithms.fedloom.exceptions import FedStateError
from exaflow.algorithms.fedloom.exceptions import FedValueError
from exaflow.algorithms.fedloom.pipeline import Pipeline
from exaflow.algorithms.fedloom.utils.interfaces import Transformer


class NoCollectives:
    def forbidden(self, *args, **kwargs):
        pytest.fail("Pointwise transformations must not call aggregation operations.")

    sum = min = max = union = forbidden


@pytest.fixture(
    params=[
        (AsinhTransformer, math.asinh),
        (SqrtTransformer, math.sqrt),
        (Log1pTransformer, math.log1p),
    ],
    ids=["asinh", "sqrt", "log1p"],
)
def primitive(request):
    return request.param


def fit(model, frame, names):
    return model.fit(
        agg_client=NoCollectives(),
        data=frame,
        categorical_vars=[],
        numerical_vars=names,
    )


def transform(model, frame, names):
    return model.transform(frame, categorical_vars=[], numerical_vars=names)


def reference(frame, names, operation):
    values = frame[names].to_numpy(dtype=float, na_value=np.nan)
    return np.array(
        [
            [np.nan if np.isnan(value) else operation(value) for value in row]
            for row in values
        ]
    ).reshape(len(frame), len(names))


def test_native_exports_fitted_lifecycle_and_owned_output(primitive, monkeypatch):
    cls, operation = primitive
    assert getattr(fedloom, cls.__name__) is cls
    assert getattr(feature_engineering, cls.__name__) is cls
    model = cls()
    frame = pd.DataFrame(
        {"x": [0.0, 1.0, 9.0], "y": [4.0, 16.0, 25.0], "unused": ["text"] * 3}
    )
    original = frame.copy(deep=True)
    names = ["y", "x"]
    assert fit(model, frame, names) is None
    assert isinstance(model, Transformer)
    assert (
        model.get_feature_names_out(categorical_vars=[], numerical_vars=names) == names
    )
    assert not hasattr(model, "recipe_") and not hasattr(model, "from_recipe")
    monkeypatch.setattr(
        model, "fit", lambda **_: pytest.fail("transform must not refit")
    )
    new = pd.DataFrame({"x": [4.0, np.nan], "y": [36.0, 49.0], "unused": ["other"] * 2})
    result = transform(model, new, names)
    np.testing.assert_allclose(result, reference(new, names, operation), equal_nan=True)
    result[0, 0] = -999
    assert new["y"].iloc[0] == 36
    pd.testing.assert_frame_equal(frame, original)


@pytest.mark.parametrize("dtype", ["Int64", "Float64"])
def test_nullable_values_are_preserved_by_fit_transform(primitive, dtype):
    cls, operation = primitive
    frame = pd.DataFrame(
        {"x": pd.Series([1, pd.NA, 9], dtype=dtype), "y": [4.0, 16.0, np.nan]}
    )
    original = frame.copy(deep=True)
    result = cls().fit_transform(
        agg_client=NoCollectives(),
        data=frame,
        categorical_vars=[],
        numerical_vars=["y", "x"],
    )
    np.testing.assert_allclose(
        result, reference(frame, ["y", "x"], operation), equal_nan=True
    )
    pd.testing.assert_frame_equal(frame, original)


@pytest.mark.parametrize(
    "frame",
    [
        pd.DataFrame({"x": pd.Series(dtype=float)}),
        pd.DataFrame({"x": [np.nan, np.nan]}),
        pd.DataFrame({"x": pd.Series([pd.NA], dtype="Int64")}),
    ],
)
def test_empty_and_all_missing_fit_require_no_global_observations(primitive, frame):
    cls, operation = primitive
    model = cls()
    assert fit(model, frame, ["x"]) is None
    result = transform(model, frame, ["x"])
    assert result.shape == (len(frame), 1)
    assert np.isnan(result).all()
    np.testing.assert_allclose(
        transform(model, pd.DataFrame({"x": [4.0]}), ["x"]), [[operation(4.0)]]
    )


@pytest.mark.parametrize("split", [0, 1, 4])
def test_partition_stability_without_a_collective_coordinator(primitive, split):
    cls, operation = primitive
    frame = pd.DataFrame({"x": [0.0, np.nan, 4.0, 9.0], "y": [1.0, 4.0, 16.0, 25.0]})
    results = []
    for part in (frame.iloc[:split], frame.iloc[split:]):
        model = cls()
        fit(model, part, ["x", "y"])
        results.append(transform(model, part, ["x", "y"]))
    np.testing.assert_allclose(
        np.concatenate(results), reference(frame, ["x", "y"], operation), equal_nan=True
    )


def test_unfitted_operations_and_feature_order_mismatch_are_rejected(primitive):
    cls, _ = primitive
    frame = pd.DataFrame({"x": [1.0], "y": [4.0]})
    model = cls()
    with pytest.raises(FedStateError):
        transform(model, frame, ["x", "y"])
    with pytest.raises(FedStateError):
        model.get_feature_names_out(categorical_vars=[], numerical_vars=["x", "y"])
    fit(model, frame, ["x", "y"])
    with pytest.raises(FedValueError):
        transform(model, frame, ["y", "x"])


@pytest.mark.parametrize("phase", ["fit", "transform"])
@pytest.mark.parametrize("values", [[np.inf], [-np.inf], ["bad"]])
def test_invalid_observations_are_rejected_without_aggregation(
    primitive, phase, values
):
    cls, _ = primitive
    model = cls()
    fit(model, pd.DataFrame({"x": [1.0]}), ["x"])
    with pytest.raises(FedValueError):
        if phase == "fit":
            fit(model, pd.DataFrame({"x": values}), ["x"])
        else:
            transform(model, pd.DataFrame({"x": values}), ["x"])


def test_failed_fit_does_not_publish_or_overwrite_schema(primitive):
    cls, operation = primitive
    model = cls()
    invalid = pd.DataFrame({"other": [np.inf]})
    with pytest.raises(FedValueError):
        fit(model, invalid, ["other"])
    assert not hasattr(model, "feature_names_in_")
    fit(model, pd.DataFrame({"x": [1.0]}), ["x"])
    with pytest.raises(FedValueError):
        fit(model, invalid, ["other"])
    assert model.feature_names_in_ == ["x"]
    np.testing.assert_allclose(
        transform(model, pd.DataFrame({"x": [4.0]}), ["x"]), [[operation(4.0)]]
    )
    fit(model, pd.DataFrame({"other": [9.0]}), ["other"])
    assert model.feature_names_in_ == ["other"]


def test_native_pipeline_and_column_transformer_require_no_changes(primitive):
    cls, operation = primitive
    frame = pd.DataFrame({"x": [1.0, 4.0, 9.0], "keep": [2.0, 3.0, 5.0]})
    pipeline = Pipeline([("prepare", cls())])
    pipeline.fit(
        agg_client=NoCollectives(),
        data=frame,
        categorical_vars=[],
        numerical_vars=["x"],
    )
    np.testing.assert_allclose(
        pipeline.transform(frame, categorical_vars=[], numerical_vars=["x"]),
        reference(frame, ["x"], operation),
    )
    columns = ColumnTransformer([("prepare", cls(), ["x"])], remainder="passthrough")
    columns.fit(
        agg_client=NoCollectives(),
        data=frame,
        categorical_vars=[],
        numerical_vars=list(frame),
    )
    expected = np.column_stack([reference(frame, ["x"], operation), frame["keep"]])
    np.testing.assert_allclose(
        columns.transform(frame, categorical_vars=[], numerical_vars=list(frame)),
        expected,
    )
