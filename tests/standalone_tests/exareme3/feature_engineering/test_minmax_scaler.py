"""MinMaxScaler specification, controller validation and worker integration."""

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy

import numpy as np
import pandas as pd
import pytest
from google.protobuf.json_format import MessageToDict
from google.protobuf.json_format import ParseDict
from pydantic import ValidationError
from sklearn.preprocessing import MinMaxScaler as ReferenceScaler

from exaflow import exareme3_preprocessing_step_classes
from exaflow.algorithms.exareme3.feature_engineering.minmax_scaler import (
    MinMaxScalerStep,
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
from tests.standalone_tests.fedloom.utils.dummy_agg_client import DummyAggClient
from tests.standalone_tests.fedloom.utils.simulated_agg_client import (
    AggregationCoordinator,
)
from tests.standalone_tests.fedloom.utils.simulated_agg_client import SimulatedAggClient


def metadata():
    return {
        name: {
            "code": name,
            "label": name,
            "sql_type": "int" if name == "constant" else "real",
            "is_categorical": False,
        }
        for name in ("x", "y", "constant")
    }


def step(*, variables=("x",), **overrides):
    return {
        "name": "minmax_scaler",
        "variables": list(variables) if isinstance(variables, tuple) else variables,
        "parameters": {
            "new_column_names": ["scaled"],
            **overrides,
        },
    }


def preprocessing_steps(selected, entry):
    return [
        {
            "name": "missing_values_handler",
            "variables": selected,
            "parameters": {"strategies": {name: "drop" for name in selected}},
        },
        entry,
    ]


def validate(entry, cdes=None, selected=None):
    cdes = metadata() if cdes is None else cdes
    selected = list(metadata()) if selected is None else selected
    request = AnalysisRequestDTO(
        inputdata={
            "data_model": "test:0.1",
            "datasets": ["test"],
            "variables": selected,
        },
        preprocessing=preprocessing_steps(selected, entry),
        algorithm={"name": "describe", "x": [], "y": selected, "parameters": {}},
    )
    return _validate_and_apply_preprocessing(
        request,
        {
            "missing_values_handler": MissingValuesHandler.get_specification(),
            "minmax_scaler": MinMaxScalerStep.get_specification(),
        },
        {name: CommonDataElement(**value) for name, value in cdes.items()},
    )


def test_registration_specification_and_dto():
    assert exareme3_preprocessing_step_classes["minmax_scaler"] is MinMaxScalerStep
    spec = MinMaxScalerStep.get_specification()
    serialized = _convert_transformer_specification_to_dto(spec).model_dump(mode="json")
    assert serialized["required_preprocessing"] == ["missing_values_handler"]
    assert set(serialized["parameters"]) == {
        "new_column_names",
        "feature_range",
    }
    assert serialized["variables"]["required"]
    assert serialized["variables"]["requires_all"] is False
    assert serialized["variables"]["min_count"] == 1
    assert serialized["parameters"]["feature_range"]["default"] == [0, 1]
    assert serialized["outputs"]["columns"][0]["column_count_from_variables"]
    assert MinMaxScalerStep.aggregation_server_required()


def test_worker_preserves_endpoints_with_asymmetric_output_bounds():
    frame = pd.DataFrame({"x": [0.0, 1.0] * 20})
    original = frame.copy(deep=True)
    source_metadata = {"x": metadata()["x"]}
    entry = step(feature_range=[-1e20, -1.0])
    validate(entry, source_metadata, selected=["x"])
    message = worker_pb2.RunUdfRequest()
    ParseDict({"preprocessing": preprocessing_steps(["x"], entry)}, message.system_args)
    transported = MessageToDict(message.system_args, preserving_proto_field_name=True)
    result, result_metadata = (
        udf_service._apply_preprocessing_steps_to_data_and_metadata(
            data=frame,
            metadata=deepcopy(source_metadata),
            preprocessing=transported["preprocessing"],
            agg_client=DummyAggClient(),
        )
    )
    np.testing.assert_array_equal(result["scaled"], [-1e20, -1.0] * 20)
    pd.testing.assert_frame_equal(result[["x"]], original)
    assert result_metadata["scaled"]["sql_type"] == "real"


@pytest.mark.parametrize("count", [1, 2, 3])
@pytest.mark.parametrize("split", [13, 27])
@pytest.mark.parametrize("bounds", [None, [-2.0, 3.0]])
def test_real_worker_transport_preserves_order_sources_and_metadata(
    count, split, bounds
):
    frame = pd.DataFrame(
        {"x": np.linspace(2, 20, 40), "y": np.arange(40.0) + 100, "constant": [5] * 40}
    )
    frame.loc[2, "x"] = np.nan
    original = frame.copy(deep=True)
    original_metadata = metadata()
    sources = list(reversed(list(frame)[:count]))
    names = [f"derived_{index}" for index in range(count)]
    entry = step(variables=sources, new_column_names=names)
    if bounds is not None:
        entry["parameters"]["feature_range"] = bounds
    prepared = validate(entry)
    assert prepared.source_inputdata.variables == list(frame)
    assert list(prepared.source_cdes) == list(frame)
    assert prepared.transformed_inputdata.variables == list(frame) + names
    coordinator = AggregationCoordinator(2)

    def run(index, part):
        message = worker_pb2.RunUdfRequest()
        ParseDict(
            {"preprocessing": preprocessing_steps(list(frame), entry)},
            message.system_args,
        )
        transported = MessageToDict(
            message.system_args, preserving_proto_field_name=True
        )
        try:
            return udf_service._apply_preprocessing_steps_to_data_and_metadata(
                data=part.copy(),
                metadata=deepcopy(original_metadata),
                preprocessing=transported["preprocessing"],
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
    cleaned = original.dropna()
    expected = ReferenceScaler(
        feature_range=(0, 1) if bounds is None else tuple(bounds)
    ).fit_transform(cleaned[sources])
    np.testing.assert_allclose(actual[names], expected)
    pd.testing.assert_frame_equal(actual[original.columns], cleaned)
    pd.testing.assert_frame_equal(frame, original)
    assert original_metadata == metadata()
    for _, result_metadata in results:
        for source in original:
            assert result_metadata[source] == original_metadata[source]
        for name in names:
            assert result_metadata[name] == {
                "code": name,
                "label": name,
                "sql_type": "real",
                "is_categorical": False,
            }
            assert prepared.transformed_cdes[name].sql_type == "real"


@pytest.mark.parametrize(
    "params",
    [
        {"variables": ["unknown"]},
        {"variables": ["x", "x"], "new_column_names": ["a", "b"]},
        {"new_column_names": ["x"]},
        {"new_column_names": [" "]},
        {"new_column_names": ["a", "b"]},
        {"variables": ["x", "y"], "new_column_names": ["a", "a"]},
        {"feature_range": [0]},
        {"feature_range": [0, 1, 2]},
        {"feature_range": [1, 1]},
        {"feature_range": [2, 1]},
        {"feature_range": [0, float("inf")]},
        {"feature_range": [0, True]},
        {"feature_range": [0, "bad"]},
        {"n_variables": 1},
        {"reusable_preprocessing": {}},
    ],
)
def test_controller_rejects_invalid_contract(params):
    with pytest.raises(BadUserInput):
        validate(step(**params))


@pytest.mark.parametrize("variables", [[], "x"])
def test_request_requires_a_nonempty_variable_list(variables):
    with pytest.raises(ValidationError, match="variables"):
        validate(step(variables=variables))


@pytest.mark.parametrize("updates", [{"is_categorical": True}, {"sql_type": "text"}])
def test_controller_rejects_nonnumerical_sources(updates):
    cdes = metadata()
    cdes["x"].update(updates)
    if updates.get("is_categorical"):
        cdes["x"]["enumerations"] = {"a": "a"}
    with pytest.raises(BadUserInput, match="preprocessing input"):
        validate(step(), cdes)


def test_collision_with_unselected_variable_uses_shared_controller_validation():
    with pytest.raises(BadUserInput, match="already exists"):
        validate(step(new_column_names=["y"]), selected=["x"])
