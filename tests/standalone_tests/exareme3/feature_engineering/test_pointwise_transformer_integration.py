"""Inline specs, typed transport and no-collective worker preprocessing."""

from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from google.protobuf.json_format import MessageToDict
from google.protobuf.json_format import ParseDict

from exaflow import exareme3_preprocessing_step_classes
from exaflow.algorithms.exareme3.feature_engineering.asinh_transformer import (
    AsinhTransformerStep,
)
from exaflow.algorithms.exareme3.feature_engineering.log1p_transformer import (
    Log1pTransformerStep,
)
from exaflow.algorithms.exareme3.feature_engineering.sqrt_transformer import (
    SqrtTransformerStep,
)
from exaflow.algorithms.exareme3.missing_values.missing_values_handler import (
    MissingValuesHandler,
)
from exaflow.algorithms.utils.inputdata_utils import Inputdata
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

METHODS = [
    ("asinh_transformer", AsinhTransformerStep, np.arcsinh),
    ("sqrt_transformer", SqrtTransformerStep, np.sqrt),
    ("log1p_transformer", Log1pTransformerStep, np.log1p),
]


@pytest.fixture(params=METHODS, ids=[item[0] for item in METHODS])
def method(request):
    return request.param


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


def params(**overrides):
    return {"new_column_names": ["derived"], **overrides}


def preprocessing_steps(name, sources, parameters, selected):
    return [
        {
            "name": "missing_values_handler",
            "parameters": {"strategies": {variable: "drop" for variable in selected}},
        },
        {"name": name, "parameters": {"source_variables": sources, **parameters}},
    ]


def validate(method, parameters, *, sources=("x",), cdes=None, selected=None):
    name, step_cls, _ = method
    cdes = metadata() if cdes is None else cdes
    selected = list(metadata()) if selected is None else selected
    request = AnalysisRequestDTO(
        inputdata={
            "data_model": "test:0.1",
            "datasets": ["test"],
            "variables": selected,
        },
        preprocessing=preprocessing_steps(name, list(sources), parameters, selected),
        algorithm={"name": "describe", "x": [], "y": selected, "parameters": {}},
    )
    return _validate_and_apply_preprocessing(
        request,
        {
            name: step_cls.get_specification(),
            "missing_values_handler": MissingValuesHandler.get_specification(),
        },
        {key: CommonDataElement(**value) for key, value in cdes.items()},
    )


def test_registration_inline_specs_and_dto_declare_no_aggregation(method):
    name, step_cls, _ = method
    assert exareme3_preprocessing_step_classes[name] is step_cls
    dto = _convert_transformer_specification_to_dto(
        step_cls.get_specification()
    ).model_dump(mode="json")
    assert set(dto["parameters"]) == {"source_variables", "new_column_names"}
    assert dto["parameters"]["source_variables"]["multiple"]
    assert dto["required_preprocessing"] == ["missing_values_handler"]
    assert dto["outputs"]["columns"][0]["column_count_param"] == "source_variables"
    assert dto["outputs"]["columns"][0]["type"] == "real"
    assert step_cls.get_specification().components == []
    assert not udf_service._preprocessing_requires_aggregation_server(
        preprocessing_steps(name, ["x"], params(), ["x"])
    )


@pytest.mark.parametrize("count", [1, 2, 3])
@pytest.mark.parametrize("split", [0, 1, 4])
def test_real_transport_and_worker_loop_preserve_sources_order_metadata_and_empty_sites(
    method, count, split
):
    name, _, operation = method
    frame = pd.DataFrame(
        {
            "x": pd.Series([1, pd.NA, 4, 9], dtype="Int64"),
            "y": [4.0, 9.0, 16.0, 25.0],
            "constant": [0] * 4,
        }
    )
    original = frame.copy(deep=True)
    source_metadata = metadata()
    sources = list(reversed(list(frame)[:count]))
    names = [f"derived_{index}" for index in range(count)]
    parameters = params(new_column_names=names)
    inputdata, cdes = validate(method, parameters, sources=sources)
    assert inputdata.variables == list(frame) + names
    message = worker_pb2.RunUdfRequest()
    ParseDict(
        {"preprocessing": preprocessing_steps(name, sources, parameters, list(frame))},
        message.system_args,
    )
    transported = MessageToDict(message.system_args, preserving_proto_field_name=True)
    results = []
    for part in (frame.iloc[:split], frame.iloc[split:]):
        results.append(
            udf_service._apply_preprocessing_steps_to_data_and_metadata(
                data=part.copy(),
                metadata=deepcopy(source_metadata),
                preprocessing=transported["preprocessing"],
                check_min_rows=False,
                agg_client=None,
            )
        )
    actual = pd.concat([result[0] for result in results])
    complete = original.dropna()
    np.testing.assert_allclose(
        actual[names],
        operation(complete[sources].to_numpy(dtype=float)),
    )
    pd.testing.assert_frame_equal(actual[original.columns], complete)
    pd.testing.assert_frame_equal(frame, original)
    assert source_metadata == metadata()
    for _, result_metadata in results:
        assert {key: result_metadata[key] for key in original} == source_metadata
        for key in names:
            assert result_metadata[key] == {
                "code": key,
                "label": key,
                "sql_type": "real",
                "is_categorical": False,
            }
            assert cdes[key].sql_type == "real"


@pytest.mark.parametrize(
    "sources, overrides",
    [
        (["unknown"], {}),
        (["x", "x"], {"new_column_names": ["a", "b"]}),
        (["x"], {"new_column_names": ["x"]}),
        (["x"], {"new_column_names": [" "]}),
        (["x"], {"new_column_names": ["a", "b"]}),
        (["x", "y"], {"new_column_names": ["a", "a"]}),
        (["x"], {"n_variables": 1}),
        (["x"], {"reusable_preprocessing": {}}),
        (["x"], {"method": "other"}),
    ],
)
def test_common_request_validation_rejects_invalid_contract(method, sources, overrides):
    with pytest.raises(BadUserInput):
        validate(method, params(**overrides), sources=sources)


@pytest.mark.parametrize(
    "updates, message",
    [
        ({"is_categorical": True}, "numerical"),
        ({"sql_type": "text"}, "numerical"),
    ],
)
def test_numerical_source_metadata_requirement_is_not_a_name_enum_check(
    method, updates, message
):
    cdes = metadata()
    cdes["x"].update(updates)
    if updates.get("is_categorical"):
        cdes["x"]["enumerations"] = {"a": "a"}
    with pytest.raises(BadUserInput, match=message):
        validate(method, params(), cdes=cdes)


def test_unselected_output_collision_uses_shared_controller_validation(method):
    with pytest.raises(BadUserInput, match="already exists"):
        validate(method, params(new_column_names=["y"]), selected=["x"])


def test_real_worker_never_constructs_an_aggregation_client_for_a_local_udf(
    method, monkeypatch
):
    name, _, operation = method
    frame = pd.DataFrame({"x": [1.0, 4.0, 9.0]})
    monkeypatch.setattr(
        udf_service,
        "_get_udf_or_raise",
        lambda _: lambda data: {"values": data["derived"].tolist()},
    )
    monkeypatch.setattr(
        udf_service, "_wrap_udf_with_lazy_aggregation_if_enabled", lambda _, udf: udf
    )
    monkeypatch.setattr(
        udf_service, "_load_worker_data_for_udf", lambda **_: frame.copy()
    )
    monkeypatch.setattr(
        udf_service.exareme3_registry, "min_rows_check_required", lambda _: False
    )
    monkeypatch.setattr(
        udf_service.exareme3_registry, "aggregation_server_required", lambda _: False
    )
    monkeypatch.setattr(
        udf_service,
        "AggregationClient",
        lambda **_: pytest.fail("No client should be constructed"),
    )

    def run():
        return udf_service.run_udf(
            request_id="pointwise-test",
            udf_registry_key="pointwise-test",
            kw_args={},
            system_args=SimpleNamespace(
                context_id="pointwise-test",
                preprocessing=preprocessing_steps(name, ["x"], params(), ["x"]),
                metadata=metadata(),
                inputdata=Inputdata(
                    data_model="test:0.1", datasets=["test"], variables=["x"]
                ),
                add_dataset_variable=False,
            ),
        )

    np.testing.assert_allclose(run()["values"], operation(frame["x"]))
    frame = pd.DataFrame({"x": [np.inf]})
    with pytest.raises(BadUserInput, match="infinite"):
        run()
    if name != "asinh_transformer":
        frame = pd.DataFrame({"x": [-0.5]})
        with pytest.raises(BadUserInput, match="nonnegative"):
            run()
    frame = pd.DataFrame({"x": [4.0]})
    np.testing.assert_allclose(run()["values"], operation(frame["x"]))
