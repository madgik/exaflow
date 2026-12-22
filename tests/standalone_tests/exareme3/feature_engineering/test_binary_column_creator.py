import pandas as pd
import pytest

from exaflow.algorithms.exareme3.feature_engineering.binary_column_creator import (
    BinaryColumnCreator,
)
from exaflow.worker_communication import BadUserInput


def test_binary_output_preserves_sources_and_uses_ordered_integer_codes():
    data = pd.DataFrame(
        {
            "group": [1, 2, 1, 3],
            "stage": [2, 0, 0, 1],
            "score": [0.5, 0.6, 0.2, 0.1],
        },
        index=[4, 8, 9, 12],
    )
    original = data.copy()
    step = BinaryColumnCreator(
        variables=list(data),
        params={
            "new_column_names": ["event"],
            "filter": {
                "condition": "OR",
                "rules": [
                    {"id": "score", "operator": "greater", "value": 0.5},
                    {
                        "condition": "AND",
                        "rules": [
                            {"id": "group", "operator": "in", "value": [1, 2]},
                            {"id": "stage", "operator": "greater", "value": 0},
                        ],
                    },
                ],
            },
        },
    )
    result, metadata = step.transform_data_and_metadata(data=data, metadata={})

    pd.testing.assert_frame_equal(result[original.columns], original)
    assert result["event"].tolist() == [1, 1, 0, 0]
    assert result["event"].dtype == "Int64"
    assert metadata["event"]["type"] == "binary"
    assert list(metadata["event"]["enumerations"].items()) == [(0, "0"), (1, "1")]
    assert not step.check_min_rows


@pytest.mark.parametrize("dtype", ["Int32", "Int64"])
@pytest.mark.parametrize("values, expected", [([1, pd.NA, 2], [1, 0, 0]), ([], [])])
def test_binary_creator_handles_nullable_and_empty_inputs(dtype, values, expected):
    data = pd.DataFrame({"code": pd.Series(values, dtype=dtype)})
    step = BinaryColumnCreator(
        variables=["code"],
        params={
            "new_column_names": ["event"],
            "filter": {"id": "code", "operator": "equal", "value": 1},
        },
    )
    result = step.transform_data(data=data)
    pd.testing.assert_series_equal(
        result["event"], pd.Series(expected, dtype="Int64", name="event")
    )


@pytest.mark.parametrize("names", [[], ["a", "b"], [" "], ["score"]])
def test_binary_creator_requires_one_new_name(names):
    step = BinaryColumnCreator(
        variables=["score"],
        params={
            "new_column_names": names,
            "filter": {"id": "score", "operator": "greater", "value": 0},
        },
    )
    with pytest.raises(BadUserInput, match="new_column_names|already exists"):
        step.transform_data_and_metadata(
            data=pd.DataFrame({"score": [1.5]}),
            metadata={"score": {"type": "continuous"}},
        )
