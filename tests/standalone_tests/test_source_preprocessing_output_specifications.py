"""Source-derived metadata shares the existing count/name/transport contract."""

from copy import deepcopy

import pytest
from google.protobuf.json_format import MessageToDict
from google.protobuf.json_format import ParseDict
from pydantic import ValidationError

from exaflow.algorithms import specifications as specs
from exaflow.algorithms.utils.output_specifications import resolve_output_metadata
from exaflow.algorithms.utils.output_specifications import validate_output_metadata
from exaflow.controller.services.api.algorithm_spec_dtos import (
    _convert_transformer_specification_to_dto,
)
from exaflow.protos.worker import worker_pb2
from exaflow.worker_communication import BadUserInput
from exaflow.worker_communication import CommonDataElement
from tests.standalone_tests.test_preprocessing_output_specifications import _parameter
from tests.standalone_tests.test_preprocessing_output_specifications import _spec


def specification(**changes):
    return _spec(
        [{"source_variables_param": "sources", "numerical_type": "real", **changes}],
        sources=_parameter(specs.ParameterType.TEXT, multiple=True),
    )


def metadata():
    return {
        "age": {
            "code": "age",
            "label": "Age",
            "sql_type": "int",
            "is_categorical": False,
            "min": 0,
            "max": 100,
        },
        "group": {
            "code": "group",
            "label": "Group",
            "sql_type": "text",
            "is_categorical": True,
            "enumerations": {"F": "Female", "M": "Male"},
        },
    }


@pytest.mark.parametrize("count", [1, 2])
@pytest.mark.parametrize("as_models", [False, True])
def test_source_metadata_order_type_labels_and_transport(count, as_models):
    meta = metadata()
    sources = ["group", "age"][:count]
    params = {
        "sources": sources,
        "new_column_names": [f"new_{i}" for i in range(count)],
    }
    original = deepcopy(meta)
    if as_models:
        meta = {k: CommonDataElement(**v) for k, v in meta.items()}
    message = worker_pb2.RunUdfRequest()
    ParseDict(
        {"preprocessing": [{"name": "test_projection", "parameters": params}]},
        message.system_args,
    )
    transported = MessageToDict(message.system_args)["preprocessing"][0]["parameters"]
    resolved = resolve_output_metadata(specification(), transported, meta)
    assert list(resolved) == params["new_column_names"]
    assert resolved["new_0"]["enumerations"] == original["group"]["enumerations"]
    assert resolved["new_0"]["sql_type"] == "text"
    if count == 2:
        assert resolved["new_1"] == {
            "code": "new_1",
            "label": "new_1",
            "sql_type": "real",
            "is_categorical": False,
        }
    resolved["new_0"]["enumerations"]["F"] = "Changed"
    assert original["group"]["enumerations"]["F"] == "Female"
    assert (meta["group"].enumerations if as_models else meta["group"]["enumerations"])[
        "F"
    ] == "Female"


def test_inherit_without_numeric_override_preserves_integer_type():
    resolved = resolve_output_metadata(
        specification(numerical_type=None),
        {"sources": ["age"], "new_column_names": ["new_age"]},
        metadata(),
    )
    assert resolved["new_age"]["sql_type"] == "int"


def test_dto_keeps_source_reference_and_numerical_override():
    dto = _convert_transformer_specification_to_dto(specification()).model_dump(
        mode="json"
    )
    assert dto["outputs"]["columns"][0] == {
        "type": None,
        "stattype": None,
        "column_count_param": None,
        "enumerations": None,
        "source_variables_param": "sources",
        "numerical_type": "real",
    }


@pytest.mark.parametrize(
    "changes",
    [
        {"type": "real"},
        {"stattype": "numerical"},
        {"column_count_param": "sources"},
        {"numerical_type": "text"},
        {
            "enumerations": {
                "source_parameter_name": "rules",
                "source_type": "dict_keys",
            }
        },
    ],
)
def test_source_mode_cannot_mix_fixed_metadata_or_counts(changes):
    with pytest.raises(ValidationError):
        specification(**changes)


@pytest.mark.parametrize(
    "column",
    [
        {},
        {"type": "real"},
        {"stattype": "numerical"},
        {"type": "real", "stattype": "numerical", "numerical_type": "real"},
    ],
)
def test_fixed_mode_still_requires_complete_metadata(column):
    with pytest.raises(ValidationError):
        specs.PreprocessingOutputColumnSpecification(**column)


@pytest.mark.parametrize(
    "parameter",
    [
        _parameter(specs.ParameterType.TEXT),
        _parameter(specs.ParameterType.TEXT, multiple=True, required=False),
        _parameter(specs.ParameterType.INT, multiple=True),
    ],
)
def test_source_reference_requires_required_text_list(parameter):
    with pytest.raises(ValidationError):
        _spec([{"source_variables_param": "sources"}], sources=parameter)


@pytest.mark.parametrize(
    "sources,names",
    [
        ([], []),
        (["age"], ["a", "b"]),
        (["group", "age"], ["same", "same"]),
        (["age"], ["age"]),
        (["unknown"], ["a"]),
        ([{}], ["a"]),
        ([" "], ["a"]),
    ],
)
def test_runtime_count_names_and_source_membership(sources, names):
    with pytest.raises(BadUserInput):
        resolve_output_metadata(
            specification(), {"sources": sources, "new_column_names": names}, metadata()
        )


def test_enum_integrity_is_enforced_by_existing_metadata_validator():
    expected = resolve_output_metadata(
        specification(),
        {"sources": ["group"], "new_column_names": ["new_group"]},
        metadata(),
    )
    actual = deepcopy(expected)
    actual["new_group"]["enumerations"] = {"other": "Other"}
    with pytest.raises(ValueError, match="contradicts"):
        validate_output_metadata(expected, actual, ["new_group"])
