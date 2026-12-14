"""Inverse-hyperbolic-sine mathematics, stable extremes and zero collectives."""

import math

import numpy as np
import pandas as pd

from exaflow.algorithms.fedloom.feature_engineering.asinh_transformer import (
    AsinhTransformer,
)


def test_actual_asinh_primitive_inverts_known_hyperbolic_sines():
    expected = np.array([-3.0, -1.0, 0.0, 1.0, 3.0])
    frame = pd.DataFrame({"x": np.sinh(expected)})
    model = AsinhTransformer()
    assert (
        model.fit(
            agg_client=None, data=frame, categorical_vars=[], numerical_vars=["x"]
        )
        is None
    )
    np.testing.assert_allclose(
        model.transform(frame, categorical_vars=[], numerical_vars=["x"])[:, 0],
        expected,
    )


def test_asinh_remains_finite_for_extreme_finite_inputs_and_preserves_tiny_values():
    values = np.array(
        [-np.finfo(float).max, -1e-300, -0.0, 0.0, 1e-300, np.finfo(float).max]
    )
    frame = pd.DataFrame({"x": values})
    actual = AsinhTransformer().fit_transform(
        agg_client=None, data=frame, categorical_vars=[], numerical_vars=["x"]
    )[:, 0]
    np.testing.assert_allclose(
        actual, [math.asinh(value) for value in values], rtol=1e-15, atol=0
    )
    assert np.isfinite(actual).all()
    assert np.signbit(actual[2])


def test_asinh_accepts_negative_new_data_after_fitting_positive_values():
    model = AsinhTransformer()
    model.fit(
        agg_client=None,
        data=pd.DataFrame({"x": [1.0, 2.0]}),
        categorical_vars=[],
        numerical_vars=["x"],
    )
    result = model.transform(
        pd.DataFrame({"x": [-2.0, np.nan]}), categorical_vars=[], numerical_vars=["x"]
    )
    np.testing.assert_allclose(result, [[math.asinh(-2.0)], [np.nan]], equal_nan=True)
