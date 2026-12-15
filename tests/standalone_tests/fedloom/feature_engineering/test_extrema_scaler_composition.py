"""Native library composition for both extrema-based scalers."""

import numpy as np
import pandas as pd
import pytest

from exaflow.algorithms.fedloom import MaxAbsScaler
from exaflow.algorithms.fedloom import MinMaxScaler
from exaflow.algorithms.fedloom.compose import ColumnTransformer
from exaflow.algorithms.fedloom.pipeline import Pipeline
from tests.standalone_tests.fedloom.utils.dummy_agg_client import DummyAggClient


@pytest.mark.parametrize(
    "scaler_type,expected",
    [(MinMaxScaler, [[0], [0.5], [1]]), (MaxAbsScaler, [[-1], [0], [1]])],
)
def test_native_pipeline_and_column_transformer_accept_scalers(scaler_type, expected):
    frame = pd.DataFrame({"x": [-2.0, 0.0, 2.0], "keep": [3.0, 4.0, 5.0]})
    pipeline = Pipeline([("scale", scaler_type())])
    pipeline.fit(
        agg_client=DummyAggClient(),
        data=frame,
        categorical_vars=[],
        numerical_vars=["x"],
    )
    np.testing.assert_allclose(
        pipeline.transform(frame, categorical_vars=[], numerical_vars=["x"]), expected
    )
    columns = ColumnTransformer(
        [("scale", scaler_type(), ["x"])], remainder="passthrough"
    )
    columns.fit(
        agg_client=DummyAggClient(),
        data=frame,
        categorical_vars=[],
        numerical_vars=["x", "keep"],
    )
    np.testing.assert_allclose(
        columns.transform(frame, categorical_vars=[], numerical_vars=["x", "keep"]),
        np.column_stack([expected, frame["keep"]]),
    )
