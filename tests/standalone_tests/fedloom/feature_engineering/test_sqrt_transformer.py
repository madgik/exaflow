"""Square-root domain, known values and stable finite boundaries."""

import math

import numpy as np
import pandas as pd
import pytest

from exaflow.algorithms.fedloom.exceptions import FedObservationError
from exaflow.algorithms.fedloom.feature_engineering.sqrt_transformer import (
    SqrtTransformer,
)


def test_actual_sqrt_primitive_transforms_known_squares():
    frame = pd.DataFrame({"x": [0.0, 1.0, 4.0, 9.0, 16.0]})
    actual = SqrtTransformer().fit_transform(
        agg_client=None, data=frame, categorical_vars=[], numerical_vars=["x"]
    )
    np.testing.assert_allclose(actual[:, 0], [0, 1, 2, 3, 4])


def test_sqrt_remains_finite_for_extreme_finite_inputs():
    values = [np.nextafter(0.0, 1.0), 1e-300, np.finfo(float).max]
    frame = pd.DataFrame({"x": values})
    actual = SqrtTransformer().fit_transform(
        agg_client=None, data=frame, categorical_vars=[], numerical_vars=["x"]
    )[:, 0]
    np.testing.assert_allclose(
        actual, [math.sqrt(value) for value in values], rtol=1e-15, atol=0
    )
    assert np.isfinite(actual).all()


@pytest.mark.parametrize("phase", ["fit", "transform"])
@pytest.mark.parametrize("negative", [-1.0, -1e-300])
def test_sqrt_rejects_negative_observations_in_each_public_entrypoint(phase, negative):
    model = SqrtTransformer()
    model.fit(
        agg_client=None,
        data=pd.DataFrame({"x": [0.0, 4.0]}),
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
