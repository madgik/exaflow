"""Nonnegative log1p contract, stable small values and known inverses."""

import math

import numpy as np
import pandas as pd
import pytest

from exaflow.algorithms.fedloom.exceptions import FedObservationError
from exaflow.algorithms.fedloom.feature_engineering.log1p_transformer import (
    Log1pTransformer,
)


def test_actual_log1p_primitive_inverts_known_exponentials():
    expected = np.array([0.0, 1.0, 2.0, 4.0])
    frame = pd.DataFrame({"x": np.expm1(expected)})
    actual = Log1pTransformer().fit_transform(
        agg_client=None, data=frame, categorical_vars=[], numerical_vars=["x"]
    )
    np.testing.assert_allclose(actual[:, 0], expected)


def test_log1p_retains_tiny_values_and_remains_finite_at_float64_maximum():
    values = [np.nextafter(0.0, 1.0), 1e-20, 1e-300, np.finfo(float).max]
    frame = pd.DataFrame({"x": values})
    actual = Log1pTransformer().fit_transform(
        agg_client=None, data=frame, categorical_vars=[], numerical_vars=["x"]
    )[:, 0]
    np.testing.assert_allclose(
        actual, [math.log1p(value) for value in values], rtol=1e-15, atol=0
    )
    assert actual[1] > 0
    assert np.isfinite(actual).all()


@pytest.mark.parametrize("phase", ["fit", "transform"])
@pytest.mark.parametrize("negative", [-2.0, -1.0, -0.5, -1e-300])
def test_log1p_preserves_the_original_nonnegative_input_contract(phase, negative):
    model = Log1pTransformer()
    model.fit(
        agg_client=None,
        data=pd.DataFrame({"x": [0.0, 1.0]}),
        categorical_vars=[],
        numerical_vars=["x"],
    )
    invalid = pd.DataFrame({"x": [negative, np.nan]})
    with pytest.raises(FedObservationError, match="nonnegative"):
        if phase == "fit":
            model.fit(
                agg_client=None, data=invalid, categorical_vars=[], numerical_vars=["x"]
            )
        else:
            model.transform(invalid, categorical_vars=[], numerical_vars=["x"])
