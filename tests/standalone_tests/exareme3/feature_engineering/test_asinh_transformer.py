"""Method-specific runtime coverage for asinh_transformer."""

import math

import numpy as np
import pandas as pd

from exaflow.algorithms.exareme3.feature_engineering.asinh_transformer import (
    AsinhTransformerStep,
)


def test_asinh_transformer_wrapper_retains_source_without_an_aggregation_client():
    frame = pd.DataFrame({"x": [-math.sinh(1.0), 0.0, math.sinh(1.0)]})
    source = frame["x"].copy()
    step = AsinhTransformerStep(
        params={
            "source_variables": ["x"],
            "new_column_names": ["derived"],
        }
    )
    result, metadata = step.transform_data_and_metadata(
        data=frame,
        metadata={
            "x": {
                "code": "x",
                "label": "x",
                "sql_type": "real",
                "is_categorical": False,
            }
        },
    )
    pd.testing.assert_series_equal(result["x"], source)
    np.testing.assert_allclose(result["derived"], [-1.0, 0.0, 1.0], atol=1e-14)
    assert metadata["derived"] == {
        "code": "derived",
        "label": "derived",
        "sql_type": "real",
        "is_categorical": False,
    }
    assert not step.aggregation_server_required()
