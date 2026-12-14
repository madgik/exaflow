"""Fixed-width indicators using the native named-column transformer contract."""

import numpy as np
import pandas as pd
import pytest
from sklearn.impute import MissingIndicator as ReferenceIndicator

from exaflow.algorithms.fedloom import MissingIndicator
from exaflow.algorithms.fedloom.exceptions import FedStateError
from exaflow.algorithms.fedloom.exceptions import FedValueError
from exaflow.algorithms.fedloom.utils.interfaces import Transformer


def fit(data, categorical=None, model=None):
    categorical = [] if categorical is None else categorical
    model = MissingIndicator() if model is None else model
    assert (
        model.fit(
            agg_client=object(),
            data=data,
            categorical_vars=categorical,
            numerical_vars=[name for name in data if name not in categorical],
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


@pytest.mark.parametrize("size", [0, 1, 5])
def test_all_features_including_empty_and_all_missing(size):
    data = pd.DataFrame(
        {"missing": [np.nan] * size, "present": np.arange(size, dtype=float)}
    )
    model = fit(data)
    actual = transform(model, data)
    assert actual.shape == (size, 2)
    assert np.issubdtype(actual.dtype, np.integer)
    np.testing.assert_array_equal(actual[:, 0], np.ones(size))
    np.testing.assert_array_equal(actual[:, 1], np.zeros(size))


def test_reference_features_all_and_new_missingness_without_refitting():
    data = pd.DataFrame({"x": [1.0, 2.0, 3.0], "y": [np.nan, 2.0, 4.0]})
    new = pd.DataFrame({"x": [np.nan, 2.0, 3.0], "y": [1.0, np.nan, 4.0]})
    model = fit(data)
    reference = ReferenceIndicator(features="all").fit(data)
    np.testing.assert_array_equal(
        transform(model, new), reference.transform(new).astype(int)
    )
    assert model.get_feature_names_out(
        categorical_vars=[], numerical_vars=["x", "y"]
    ) == ["x", "y"]


def test_nullable_and_categorical_inputs_are_not_mutated_or_encoded():
    data = pd.DataFrame(
        {"x": pd.Series([1, pd.NA, 3], dtype="Int64"), "c": ["nan", None, "A"]}
    )
    original = data.copy(deep=True)
    model = fit(data, ["c"])
    np.testing.assert_array_equal(
        transform(model, data, ["c"]), [[0, 0], [1, 1], [0, 0]]
    )
    assert isinstance(model, Transformer)
    assert not hasattr(model, "recipe_")
    pd.testing.assert_frame_equal(data, original)


def test_unfitted_and_schema_changes_fail():
    data = pd.DataFrame({"x": [1.0, np.nan], "y": [np.nan, 2.0]})
    with pytest.raises(FedStateError):
        transform(MissingIndicator(), data)
    model = fit(data)
    with pytest.raises(FedValueError):
        transform(model, data[["y", "x"]])
    with pytest.raises(FedValueError):
        transform(model, data, ["x"])


@pytest.mark.parametrize("phase", ["fit", "transform"])
def test_invalid_numerical_values_are_rejected_after_nullable_conversion(phase):
    valid = pd.DataFrame({"x": [1.0, 2.0], "c": ["A", None]})
    invalid = valid.copy()
    invalid.loc[0, "x"] = np.inf
    model = MissingIndicator() if phase == "fit" else fit(valid, ["c"])
    with pytest.raises(FedValueError):
        if phase == "fit":
            fit(invalid, ["c"], model)
        else:
            transform(model, invalid, ["c"])


def test_failed_refit_preserves_previous_schema_and_fit_transform_works():
    model = fit(pd.DataFrame({"x": [1.0, None]}))
    with pytest.raises(FedValueError):
        fit(pd.DataFrame({"new": [np.inf]}), model=model)
    assert model.feature_names_in_ == ["x"]
    actual = model.fit_transform(
        agg_client=None,
        data=pd.DataFrame({"y": [None, 2.0]}),
        categorical_vars=[],
        numerical_vars=["y"],
    )
    np.testing.assert_array_equal(actual, [[1], [0]])
