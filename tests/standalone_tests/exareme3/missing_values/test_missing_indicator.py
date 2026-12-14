"""Fixed-width integer indicators through the real preprocessing loop."""

import numpy as np
import pandas as pd
import pytest

from exaflow.algorithms.exareme3.missing_values.missing_indicator import (
    MissingIndicatorStep,
)
from exaflow.worker.exareme3.udf import udf_service
from tests.standalone_tests.exareme3.missing_values.missing_value_test_utils import (
    metadata,
)
from tests.standalone_tests.exareme3.missing_values.missing_value_test_utils import (
    validate,
)


@pytest.mark.parametrize("sources", [["x"], ["c", "x"], ["y", "c", "x"]])
@pytest.mark.parametrize("empty", [False, True])
def test_indicator_order_visibility_and_integer_metadata(sources, empty):
    params = {
        "source_variables": sources,
        "new_column_names": [f"missing_{i}" for i in range(len(sources))],
    }
    inputdata, cdes = validate("missing_indicator", params)
    data = pd.DataFrame({"x": [1.0, np.nan], "y": [np.nan, 2.0], "c": [None, "A"]})
    if empty:
        data = data.iloc[:0]
    original = data.copy(deep=True)
    result, meta = udf_service._apply_preprocessing_steps_to_data_and_metadata(
        data=data,
        metadata=metadata(),
        preprocessing=[{"name": "missing_indicator", "parameters": params}],
        check_min_rows=False,
        agg_client=None,
    )
    pd.testing.assert_frame_equal(result[original.columns], original)
    for source, output in zip(sources, params["new_column_names"]):
        np.testing.assert_array_equal(
            result[output], original[source].isna().astype(int)
        )
        assert cdes[output].sql_type == meta[output]["sql_type"] == "int"
        assert not meta[output]["is_categorical"]
    assert inputdata.variables[-len(sources) :] == params["new_column_names"]


def test_indicator_chaining_uses_derived_metadata_without_refitting_statistics():
    params = {"source_variables": ["x"], "new_column_names": ["was_missing"]}
    frame = pd.DataFrame({"x": [np.nan, 1.0]})
    result, meta = udf_service._apply_preprocessing_steps_to_data_and_metadata(
        data=frame,
        metadata=metadata(),
        preprocessing=[
            {"name": "missing_indicator", "parameters": params},
            {
                "name": "missing_indicator",
                "parameters": {
                    "source_variables": ["was_missing"],
                    "new_column_names": ["indicator_missing"],
                },
            },
        ],
        check_min_rows=False,
        agg_client=None,
    )
    assert result["was_missing"].tolist() == [1, 0]
    assert result["indicator_missing"].tolist() == [0, 0]
    assert meta["indicator_missing"]["sql_type"] == "int"
