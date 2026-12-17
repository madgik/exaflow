"""RobustScaler specification, controller validation and worker integration."""

from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from google.protobuf.json_format import MessageToDict
from google.protobuf.json_format import ParseDict
from pydantic import ValidationError

from exaflow import exareme3_preprocessing_step_classes
from exaflow.algorithms.exareme3.feature_engineering.robust_scaler import (
    RobustScalerStep,
)
from exaflow.algorithms.exareme3.missing_values.missing_values_handler import (
    MissingValuesHandler,
)
from exaflow.algorithms.fedloom.exceptions import FedErrorReason
from exaflow.algorithms.utils.inputdata_utils import Inputdata
from exaflow.controller.services.api.algorithm_spec_dtos import (
    _convert_transformer_specification_to_dto,
)
from exaflow.controller.services.api.analysis_request_dtos import AnalysisRequestDTO
from exaflow.controller.services.api.analysis_request_validator import (
    _validate_and_apply_preprocessing,
)
from exaflow.protos.worker import worker_pb2
from exaflow.worker import config as worker_config
from exaflow.worker.exareme3.udf import udf_service
from exaflow.worker_communication import AnalysisExecutionError
from exaflow.worker_communication import BadUserInput
from exaflow.worker_communication import CommonDataElement
from exaflow.worker_communication import InsufficientDataError
from tests.standalone_tests.fedloom.utils.dummy_agg_client import DummyAggClient


def step(*, variables=("x",), **parameters):
    return {
        "name": "robust_scaler",
        "variables": list(variables) if isinstance(variables, tuple) else variables,
        "parameters": {"new_column_names": ["scaled"], **parameters},
    }


def preprocessing_steps(variables, entry):
    return [
        {
            "name": "missing_values_handler",
            "variables": variables,
            "parameters": {"strategies": {name: "drop" for name in variables}},
        },
        entry,
    ]


def metadata():
    return {
        name: {
            "code": name,
            "label": name,
            "sql_type": "real",
            "is_categorical": False,
            "min": 0,
            "max": 100,
        }
        for name in ["x", "y", "z"]
    }


def validate(entry, meta=None):
    meta = metadata() if meta is None else meta
    request = AnalysisRequestDTO(
        inputdata={
            "data_model": "test:0.1",
            "datasets": ["test"],
            "variables": ["x", "y", "z"],
        },
        preprocessing=preprocessing_steps(["x", "y", "z"], entry),
        algorithm={"name": "describe", "x": [], "y": ["x"], "parameters": {}},
    )
    return _validate_and_apply_preprocessing(
        request,
        {
            "missing_values_handler": MissingValuesHandler.get_specification(),
            "robust_scaler": RobustScalerStep.get_specification(),
        },
        {name: CommonDataElement(**value) for name, value in meta.items()},
    )


def test_registry_dto_and_aggregation_contract():
    assert exareme3_preprocessing_step_classes["robust_scaler"] is RobustScalerStep
    spec = RobustScalerStep.get_specification()
    dto = _convert_transformer_specification_to_dto(spec).model_dump(mode="json")
    assert dto["name"] == "robust_scaler"
    assert dto["required_preprocessing"] == ["missing_values_handler"]
    assert dto["variables"]["required"]
    assert dto["variables"]["min_count"] == 1
    assert set(dto["parameters"]) == {"new_column_names"}
    assert dto["outputs"]["columns"][0]["column_count_from_variables"]
    assert RobustScalerStep.aggregation_server_required()
    assert "transform_data_and_metadata" not in RobustScalerStep.__dict__
    validate(step())


@pytest.mark.parametrize("sources", [["x"], ["y", "x"], ["z", "x", "y"]])
def test_ordered_outputs_source_preservation_and_transport(sources):
    names = [f"scaled_{i}" for i in range(len(sources))]
    entry = step(variables=sources, new_column_names=names)
    validate(entry)
    # The actual protobuf Struct path must preserve lists, not normalize requests.
    message = worker_pb2.RunUdfRequest()
    ParseDict({"preprocessing": [entry]}, message.system_args)
    transported = MessageToDict(message.system_args)["preprocessing"][0]
    assert transported == entry
    scaler_step = RobustScalerStep(
        variables=transported["variables"], params=transported["parameters"]
    )
    frame = pd.DataFrame(
        {"x": np.arange(101.0), "y": np.arange(101.0) * 10, "z": np.arange(101.0) + 100}
    )
    original = frame.copy(deep=True)
    meta = metadata()
    result, output_meta = scaler_step.transform_data_and_metadata(
        data=frame, metadata=meta, agg_client=DummyAggClient()
    )
    pd.testing.assert_frame_equal(result[list(original.columns)], original)
    assert scaler_step.transform_variables(variables=["x", "y", "z"]) == [
        "x",
        "y",
        "z",
        *names,
    ]
    assert list(result.columns) == ["x", "y", "z", *names]
    for source, name in zip(sources, names):
        np.testing.assert_allclose(
            result[name],
            (original[source] - original[source].median())
            / (original[source].quantile(0.75) - original[source].quantile(0.25)),
        )
        assert output_meta[source] == meta[source]
        assert output_meta[name] == {
            "code": name,
            "label": name,
            "sql_type": "real",
            "is_categorical": False,
        }
    assert meta == metadata()


@pytest.mark.parametrize(
    "overrides",
    [
        {"variables": ["absent"]},
        {"variables": ["x", "x"], "new_column_names": ["a", "b"]},
        {"new_column_names": []},
        {"new_column_names": ["a", "b"]},
        {"new_column_names": [""]},
        {"new_column_names": ["  "]},
        {"new_column_names": ["x"]},
        {"new_column_names": [1]},
        {"variables": ["x", "y"], "new_column_names": ["same", "same"]},
        {"recipe": {}},
        {"n_variables": 1},
    ],
)
def test_shared_and_step_request_validation(overrides):
    with pytest.raises(BadUserInput):
        validate(step(**overrides))


@pytest.mark.parametrize("variables", [None, [], "x", [1]])
def test_request_requires_a_nonempty_variable_list(variables):
    with pytest.raises(ValidationError, match="variables"):
        validate(step(variables=variables))


@pytest.mark.parametrize(
    "changes",
    [
        {"sql_type": "text"},
        {"is_categorical": True},
        {"sql_type": "int", "is_categorical": True},
    ],
)
def test_column_references_still_require_numerical_metadata(changes):
    meta = deepcopy(metadata())
    meta["x"].update(changes)
    if meta["x"]["is_categorical"]:
        meta["x"]["enumerations"] = {"a": "a"}
    with pytest.raises(BadUserInput, match="preprocessing input"):
        validate(step(), meta)


def test_integer_constant_has_real_output_and_preserves_rows():
    frame = pd.DataFrame({"x": pd.Series([7, pd.NA, 7], dtype="Int64")})
    meta = metadata()
    meta["x"]["sql_type"] = "int"
    scaler_step = RobustScalerStep(variables=["x"], params=step()["parameters"])
    result, output_meta = scaler_step.transform_data_and_metadata(
        data=frame, metadata=meta, agg_client=DummyAggClient()
    )
    np.testing.assert_allclose(result["scaled"], [0.0, np.nan, 0.0], equal_nan=True)
    assert str(result["x"].dtype) == "Int64"
    assert output_meta["scaled"]["sql_type"] == "real"


def test_low_outlier_keeps_derived_values_centered_and_nonconstant():
    frame = pd.DataFrame({"x": np.r_[-1e20, np.arange(1.0, 102.0)]})
    original = frame.copy(deep=True)
    meta = metadata()
    scaler_step = RobustScalerStep(variables=["x"], params=step()["parameters"])
    result, output_meta = scaler_step.transform_data_and_metadata(
        data=frame, metadata=meta, agg_client=DummyAggClient()
    )
    np.testing.assert_allclose(np.diff(result["scaled"].iloc[1:]), 1.0 / 51.0)
    assert result["scaled"].iloc[50] <= 0.0 <= result["scaled"].iloc[51]
    pd.testing.assert_frame_equal(result[["x"]], original)
    assert output_meta["x"] == meta["x"]
    assert output_meta["scaled"]["sql_type"] == "real"


def test_narrow_large_offset_cluster_produces_valid_derived_column():
    values = np.r_[0.0, 1e12 + np.arange(101) * 0.000125]
    frame = pd.DataFrame({"x": np.r_[values, np.nan]})
    original = frame.copy(deep=True)
    meta = metadata()
    meta["x"].update(min=0.0, max=float(values.max()))
    scaler_step = RobustScalerStep(variables=["x"], params=step()["parameters"])
    result, output_meta = scaler_step.transform_data_and_metadata(
        data=frame, metadata=meta, agg_client=DummyAggClient()
    )
    expected = np.quantile(values, [0.25, 0.5, 0.75], method="inverted_cdf")
    scale = expected[2] - expected[0]
    assert scale > 0
    # One ULP of median approximation is acceptable; unit-scale fallback is not.
    np.testing.assert_allclose(
        result["scaled"].iloc[1:-1],
        (values[1:] - expected[1]) / scale,
        atol=np.spacing(1e12) / scale,
        rtol=4 * np.finfo(float).eps,
    )
    assert np.isnan(result["scaled"].iloc[-1])
    pd.testing.assert_frame_equal(result[["x"]], original)
    assert output_meta["x"] == meta["x"]
    assert output_meta["scaled"]["sql_type"] == "real"


class Client(DummyAggClient):
    unregistered = False
    closed = False

    def unregister(self):
        self.unregistered = True

    def close(self):
        self.closed = True


def run_worker(monkeypatch, frame, client):
    monkeypatch.setattr(
        udf_service, "_get_udf_or_raise", lambda _: lambda data: {"rows": len(data)}
    )
    monkeypatch.setattr(
        udf_service, "_wrap_udf_with_lazy_aggregation_if_enabled", lambda _, udf: udf
    )
    monkeypatch.setattr(udf_service, "_load_worker_data_for_udf", lambda **_: frame)
    monkeypatch.setattr(
        udf_service, "_create_aggregation_client_if_required", lambda **_: client
    )
    monkeypatch.setattr(
        udf_service.exareme3_registry,
        "min_rows_check_required",
        lambda _: False,
    )
    monkeypatch.setattr(
        udf_service.exareme3_registry, "aggregation_server_required", lambda _: False
    )
    return udf_service.run_udf(
        request_id="robust-test",
        udf_registry_key="robust-test",
        kw_args={},
        system_args=SimpleNamespace(
            context_id="robust-test",
            preprocessing=preprocessing_steps(["x"], step()),
            metadata=metadata(),
            inputdata=Inputdata(
                data_model="test:0.1", datasets=["test"], variables=["x"]
            ),
            add_dataset_variable=False,
        ),
    )


@pytest.mark.parametrize(
    "values,target,reason",
    [
        ([np.inf] * 10, BadUserInput, FedErrorReason.NUMERICAL_INPUT_INFINITE),
        (
            [-1e308, 1e308] * 5,
            AnalysisExecutionError,
            FedErrorReason.ROBUST_SCALER_STATISTICS_INVALID,
        ),
    ],
)
def test_worker_translation_cleanup_and_following_request(
    monkeypatch, values, target, reason
):
    monkeypatch.setattr(worker_config.privacy, "minimum_row_count", 10)
    client = Client()
    with pytest.raises(target) as caught:
        run_worker(monkeypatch, pd.DataFrame({"x": values}), client)
    assert caught.value.__cause__.reason is reason
    assert client.unregistered and client.closed
    following = Client()
    assert run_worker(monkeypatch, pd.DataFrame({"x": np.arange(20.0)}), following) == {
        "rows": 20
    }
    assert following.closed and not following.unregistered


def test_worker_checks_minimum_after_dropping_missing_rows(monkeypatch):
    monkeypatch.setattr(worker_config.privacy, "minimum_row_count", 10)
    client = Client()

    def unexpected_sum(*args):
        pytest.fail("A below-minimum worker contributed to the fit")

    monkeypatch.setattr(client, "sum", unexpected_sum)
    with pytest.raises(InsufficientDataError, match="returned 9 rows"):
        run_worker(
            monkeypatch, pd.DataFrame({"x": np.r_[np.arange(9.0), np.nan]}), client
        )
    assert client.closed and client.unregistered


def test_small_dataset_contributions_are_not_excluded_or_checked_separately(
    monkeypatch,
):
    monkeypatch.setattr(worker_config.privacy, "minimum_row_count", 10)
    frame = pd.DataFrame(
        {
            "dataset": ["small"] * 2 + ["large"] * 10,
            "x": [100.0, 200.0] + list(np.arange(10.0)),
        }
    )
    original = frame.copy(deep=True)
    result, _ = udf_service._apply_preprocessing_steps_to_data_and_metadata(
        data=frame,
        metadata=metadata(),
        preprocessing=preprocessing_steps(["x"], step()),
        agg_client=DummyAggClient(),
    )
    pd.testing.assert_frame_equal(result[list(original.columns)], original)
    assert len(result) == 12
    assert np.isfinite(result["scaled"]).all()
