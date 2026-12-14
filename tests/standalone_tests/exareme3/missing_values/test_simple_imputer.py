"""Source-derived imputation through controller, protobuf and worker hooks."""

import numpy as np
import pandas as pd
import pytest
from google.protobuf.json_format import MessageToDict
from google.protobuf.json_format import ParseDict

from exaflow.algorithms.exareme3.missing_values.simple_imputer import SimpleImputerStep
from exaflow.algorithms.utils.inputdata_utils import Inputdata
from exaflow.protos.worker import worker_pb2
from exaflow.worker_communication import BadUserInput
from tests.standalone_tests.exareme3.missing_values.missing_value_test_utils import (
    Client,
)
from tests.standalone_tests.exareme3.missing_values.missing_value_test_utils import (
    metadata,
)
from tests.standalone_tests.exareme3.missing_values.missing_value_test_utils import (
    run_worker,
)
from tests.standalone_tests.exareme3.missing_values.missing_value_test_utils import (
    validate,
)


@pytest.mark.parametrize("sources", [["x"], ["c", "x"], ["y", "c", "x"]])
def test_ordered_mixed_outputs_preserve_source_types_enums_and_rows(sources):
    params = {
        "source_variables": sources,
        "new_column_names": [f"new_{i}" for i in range(len(sources))],
        "strategy": "constant",
    }
    if "c" in sources:
        params["fill_values"] = {"c": "B"}
    inputdata, cdes = validate("simple_imputer", params)
    message = worker_pb2.RunUdfRequest()
    ParseDict(
        {"preprocessing": [{"name": "simple_imputer", "parameters": params}]},
        message.system_args,
    )
    transported = MessageToDict(message.system_args)["preprocessing"][0]["parameters"]
    data = pd.DataFrame(
        {"x": [1.0, np.nan, 3.0], "y": [2.0, np.nan, 6.0], "c": ["A", None, "B"]},
        index=[40, 10, 70],
    )
    original = data.copy(deep=True)
    step = SimpleImputerStep(params=transported)
    result, meta = step.transform_data_and_metadata(
        data=data, metadata=metadata(), agg_client=Client()
    )
    pd.testing.assert_frame_equal(result[original.columns], original)
    assert list(result.columns[-len(sources) :]) == params["new_column_names"]
    for source, output in zip(sources, params["new_column_names"]):
        assert (
            cdes[output].sql_type
            == meta[output]["sql_type"]
            == ("text" if source == "c" else "real")
        )
        assert result.loc[10, output] == ("B" if source == "c" else 0.0)
        if source == "c":
            assert meta[output]["enumerations"] == metadata()["c"]["enumerations"]
    assert inputdata.variables[-len(sources) :] == params["new_column_names"]


def test_integer_category_codes_remain_nominal_integers():
    params = {
        "source_variables": ["ci"],
        "new_column_names": ["new_ci"],
        "strategy": "most_frequent",
    }
    validate("simple_imputer", params)
    frame = pd.DataFrame({"ci": [0.0, np.nan, 1.0, 1.0]})
    result, meta = SimpleImputerStep(params=params).transform_data_and_metadata(
        data=frame, metadata=metadata(), agg_client=Client()
    )
    assert result["new_ci"].tolist() == [0, 1, 1, 1]
    assert meta["new_ci"]["is_categorical"] and meta["new_ci"]["sql_type"] == "int"
    assert meta["new_ci"]["enumerations"] == metadata()["ci"]["enumerations"]


@pytest.mark.parametrize(
    "sources,strategy,fills",
    [
        (["c"], "mean", {}),
        (["c"], "median", {}),
        (["x"], "most_frequent", {}),
        (["c"], "constant", {}),
        (["x"], "mean", {"x": 1}),
        (["x"], "constant", {"y": 1}),
        (["c"], "constant", {"c": "unknown"}),
    ],
)
def test_strategy_and_fill_constraints(sources, strategy, fills):
    with pytest.raises(BadUserInput):
        validate(
            "simple_imputer",
            {
                "source_variables": sources,
                "new_column_names": ["new"],
                "strategy": strategy,
                **({"fill_values": fills} if fills else {}),
            },
        )


def test_unknown_category_failure_uses_worker_cleanup_and_next_request_succeeds(
    monkeypatch,
):
    params = {
        "source_variables": ["c"],
        "new_column_names": ["new_c"],
        "strategy": "most_frequent",
    }
    client = Client()
    with pytest.raises(BadUserInput, match="approved vocabulary"):
        run_worker(
            monkeypatch,
            "simple_imputer",
            params,
            pd.DataFrame({"c": ["identifier", None]}),
            client,
        )
    assert client.unregistered and client.closed
    following = Client()
    result = run_worker(
        monkeypatch,
        "simple_imputer",
        params,
        pd.DataFrame({"c": ["A", "B", None]}),
        following,
    )
    assert result["rows"] == 3 and "new_c" in result["columns"]
    assert following.closed and not following.unregistered


def test_boolean_is_not_a_numerical_category_code():
    with pytest.raises(BadUserInput):
        validate(
            "simple_imputer",
            {
                "source_variables": ["ci"],
                "new_column_names": ["new_ci"],
                "strategy": "constant",
                "fill_values": {"ci": False},
            },
        )
