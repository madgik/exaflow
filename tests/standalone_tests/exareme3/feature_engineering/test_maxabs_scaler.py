"""MaxAbsScaler specifications, shared validation and worker integration."""

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy

import numpy as np
import pandas as pd
import pytest
from google.protobuf.json_format import MessageToDict
from google.protobuf.json_format import ParseDict
from sklearn.preprocessing import MaxAbsScaler as ReferenceScaler

from exaflow import exareme3_preprocessing_step_classes
from exaflow.algorithms.exareme3.feature_engineering.maxabs_scaler import (
    MaxAbsScalerStep,
)
from exaflow.algorithms.exareme3.missing_values.missing_values_handler import (
    MissingValuesHandler,
)
from exaflow.controller.services.api.algorithm_spec_dtos import (
    _convert_transformer_specification_to_dto,
)
from exaflow.controller.services.api.analysis_request_dtos import AnalysisRequestDTO
from exaflow.controller.services.api.analysis_request_validator import (
    _validate_and_apply_preprocessing,
)
from exaflow.protos.worker import worker_pb2
from exaflow.worker.exareme3.udf import udf_service
from exaflow.worker_communication import BadUserInput
from exaflow.worker_communication import CommonDataElement
from tests.standalone_tests.fedloom.utils.simulated_agg_client import (
    AggregationCoordinator,
)
from tests.standalone_tests.fedloom.utils.simulated_agg_client import SimulatedAggClient


def metadata():
    return {
        name: {
            "code": name,
            "label": name,
            "sql_type": "int" if name == "zero" else "real",
            "is_categorical": False,
        }
        for name in ("x", "y", "zero")
    }


def step(**overrides):
    return {
        "name": "maxabs_scaler",
        "parameters": {
            "source_variables": ["x"],
            "new_column_names": ["scaled"],
            **overrides,
        },
    }


def validate(params, cdes=None, selected=None):
    cdes = metadata() if cdes is None else cdes
    selected = list(metadata()) if selected is None else selected
    request = AnalysisRequestDTO(
        inputdata={
            "data_model": "test:0.1",
            "datasets": ["test"],
            "variables": selected,
        },
        preprocessing=[
            {
                "name": "missing_values_handler",
                "parameters": {"strategies": {name: "drop" for name in selected}},
            },
            step(**params),
        ],
        algorithm={"name": "describe", "x": [], "y": selected, "parameters": {}},
    )
    return _validate_and_apply_preprocessing(
        request,
        {
            "missing_values_handler": MissingValuesHandler.get_specification(),
            "maxabs_scaler": MaxAbsScalerStep.get_specification(),
        },
        {name: CommonDataElement(**value) for name, value in cdes.items()},
    )


def test_registration_specification_and_dto():
    assert exareme3_preprocessing_step_classes["maxabs_scaler"] is MaxAbsScalerStep
    spec = MaxAbsScalerStep.get_specification()
    serialized = _convert_transformer_specification_to_dto(spec).model_dump(mode="json")
    assert serialized["required_preprocessing"] == ["missing_values_handler"]
    assert set(serialized["parameters"]) == {"source_variables", "new_column_names"}
    assert serialized["parameters"]["source_variables"]["multiple"]
    assert (
        serialized["outputs"]["columns"][0]["column_count_param"] == "source_variables"
    )
    assert MaxAbsScalerStep.aggregation_server_required()


@pytest.mark.parametrize("count", [1, 2, 3])
@pytest.mark.parametrize("split", [0, 13, 40])
def test_real_worker_transport_preserves_order_sources_metadata_and_empty_sites(
    count, split
):
    frame = pd.DataFrame(
        {"x": np.linspace(-20, 2, 40), "y": np.arange(40.0) + 100, "zero": [0] * 40}
    )
    frame.loc[2, "x"] = np.nan
    original = frame.copy(deep=True)
    source_metadata = metadata()
    sources = list(reversed(list(frame)[:count]))
    names = [f"derived_{index}" for index in range(count)]
    params = step(source_variables=sources, new_column_names=names)["parameters"]
    inputdata, cdes = validate(params)
    assert inputdata.variables == list(frame) + names
    coordinator = AggregationCoordinator(2)

    def run(index, part):
        message = worker_pb2.RunUdfRequest()
        ParseDict(
            {"preprocessing": [{"name": "maxabs_scaler", "parameters": params}]},
            message.system_args,
        )
        transported = MessageToDict(
            message.system_args, preserving_proto_field_name=True
        )
        try:
            return udf_service._apply_preprocessing_steps_to_data_and_metadata(
                data=part.copy(),
                metadata=deepcopy(source_metadata),
                preprocessing=transported["preprocessing"],
                check_min_rows=False,
                agg_client=SimulatedAggClient(worker_id=index, coordinator=coordinator),
            )
        except Exception as exc:
            coordinator.abort(exc)
            raise

    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = [
            executor.submit(run, 0, frame.iloc[:split]),
            executor.submit(run, 1, frame.iloc[split:]),
        ]
        results = [future.result(timeout=30) for future in futures]
    actual = pd.concat([result[0] for result in results])
    np.testing.assert_allclose(
        actual[names], ReferenceScaler().fit_transform(frame[sources]), equal_nan=True
    )
    pd.testing.assert_frame_equal(actual[original.columns], original)
    pd.testing.assert_frame_equal(frame, original)
    assert source_metadata == metadata()
    for _, result_metadata in results:
        for source in original:
            assert result_metadata[source] == source_metadata[source]
        for name in names:
            assert result_metadata[name] == {
                "code": name,
                "label": name,
                "sql_type": "real",
                "is_categorical": False,
            }
            assert cdes[name].sql_type == "real"


@pytest.mark.parametrize(
    "params",
    [
        {"source_variables": []},
        {"source_variables": ["unknown"]},
        {"source_variables": "x"},
        {"source_variables": ["x", "x"], "new_column_names": ["a", "b"]},
        {"new_column_names": ["x"]},
        {"new_column_names": [" "]},
        {"new_column_names": ["a", "b"]},
        {"source_variables": ["x", "y"], "new_column_names": ["a", "a"]},
        {"feature_range": [0, 1]},
        {"n_variables": 1},
        {"reusable_preprocessing": {}},
    ],
)
def test_controller_rejects_invalid_contract(params):
    with pytest.raises(BadUserInput):
        validate(params)


@pytest.mark.parametrize("updates", [{"is_categorical": True}, {"sql_type": "text"}])
def test_numerical_metadata_is_checked_where_parameter_enums_cannot(updates):
    cdes = metadata()
    cdes["x"].update(updates)
    if updates.get("is_categorical"):
        cdes["x"]["enumerations"] = {"a": "a"}
    with pytest.raises(BadUserInput, match="numerical"):
        validate({}, cdes)


def test_collision_with_unselected_variable_uses_shared_controller_validation():
    with pytest.raises(BadUserInput, match="already exists"):
        validate({"new_column_names": ["y"]}, selected=["x"])
