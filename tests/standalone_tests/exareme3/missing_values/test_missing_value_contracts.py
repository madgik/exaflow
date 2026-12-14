"""Shared runtime/request guarantees of the two derived missing-value steps."""

import numpy as np
import pandas as pd
import pytest

from exaflow import exareme3_preprocessing_step_classes
from exaflow.controller.services.api.algorithm_spec_dtos import (
    _convert_transformer_specification_to_dto,
)
from exaflow.worker import config as worker_config
from exaflow.worker.exareme3.udf import udf_service
from exaflow.worker_communication import BadUserInput
from exaflow.worker_communication import InsufficientDataError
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


@pytest.mark.parametrize("name", ["simple_imputer", "missing_indicator"])
def test_registry_specs_and_shared_base_are_native(name):
    step = exareme3_preprocessing_step_classes[name]
    assert "transform_data_and_metadata" not in step.__dict__
    dto = _convert_transformer_specification_to_dto(
        step.get_specification()
    ).model_dump(mode="json")
    assert dto["name"] == name
    assert dto["parameters"]["source_variables"]["multiple"]
    assert step.aggregation_server_required() == (name == "simple_imputer")
    assert udf_service._preprocessing_requires_aggregation_server([{"name": name}]) == (
        name == "simple_imputer"
    )
    assert "recipe" not in dto["parameters"] and "n_variables" not in dto["parameters"]


@pytest.mark.parametrize("name", ["simple_imputer", "missing_indicator"])
@pytest.mark.parametrize(
    "changes",
    [
        {"source_variables": []},
        {"source_variables": "x"},
        {"source_variables": ["absent"]},
        {"source_variables": ["x", "x"], "new_column_names": ["a", "b"]},
        {"new_column_names": []},
        {"new_column_names": ["a", "b"]},
        {"new_column_names": [" "]},
        {"new_column_names": ["x"]},
        {"source_variables": ["x", "y"], "new_column_names": ["same", "same"]},
        {"recipe": {}},
        {"n_variables": 1},
    ],
)
def test_common_request_validation_is_not_bypassed(name, changes):
    with pytest.raises(BadUserInput):
        validate(
            name, {"source_variables": ["x"], "new_column_names": ["new_x"], **changes}
        )


@pytest.mark.parametrize("name", ["simple_imputer", "missing_indicator"])
def test_source_metadata_constraints_remain_enforced_by_request_validation(name):
    meta = metadata()
    meta["x"]["sql_type"] = "text"
    with pytest.raises(BadUserInput):
        validate(
            name,
            {"source_variables": ["x"], "new_column_names": ["new_x"]},
            meta,
        )


@pytest.mark.parametrize("name", ["simple_imputer", "missing_indicator"])
def test_infinite_inputs_translate_and_cleanup_without_breaking_next_request(
    monkeypatch, name
):
    params = {"source_variables": ["x"], "new_column_names": ["new_x"]}
    client = Client()
    with pytest.raises(BadUserInput, match="infinite"):
        run_worker(monkeypatch, name, params, pd.DataFrame({"x": [np.inf]}), client)
    assert client.unregistered and client.closed
    following = Client()
    result = run_worker(
        monkeypatch, name, params, pd.DataFrame({"x": [1.0, np.nan, 3.0]}), following
    )
    assert result["rows"] == 3 and "new_x" in result["columns"]
    assert following.closed and not following.unregistered


@pytest.mark.parametrize("name", ["simple_imputer", "missing_indicator"])
def test_existing_worker_privacy_floor_is_unchanged(monkeypatch, name):
    monkeypatch.setattr(worker_config.privacy, "minimum_row_count", 10)
    client = Client()
    with pytest.raises(InsufficientDataError):
        run_worker(
            monkeypatch,
            name,
            {"source_variables": ["x"], "new_column_names": ["new"]},
            pd.DataFrame({"x": [1.0, 2.0]}),
            client,
            check_min_rows=True,
        )
    assert client.closed and client.unregistered
