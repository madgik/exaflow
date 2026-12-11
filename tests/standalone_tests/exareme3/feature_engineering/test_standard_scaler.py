"""StandardScaler registration, public contract and worker-side execution."""

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from google.protobuf.json_format import MessageToDict
from google.protobuf.json_format import ParseDict
from pydantic import ValidationError
from sklearn.preprocessing import StandardScaler as ReferenceScaler

from exaflow import exareme3_preprocessing_step_classes
from exaflow.algorithms.exareme3.feature_engineering.standard_scaler import (
    StandardScalerStep,
)
from exaflow.algorithms.exareme3.missing_values.missing_values_handler import (
    MissingValuesHandler,
)
from exaflow.algorithms.fedloom.exceptions import FedErrorReason
from exaflow.algorithms.fedloom.statistics.describe import Describe
from exaflow.algorithms.utils.inputdata_utils import Inputdata
from exaflow.controller.services.api.algorithm_spec_dtos import (
    _convert_transformer_specification_to_dto,
)
from exaflow.controller.services.api.analysis_request_dtos import AnalysisRequestDTO
from exaflow.controller.services.api.analysis_request_validator import (
    _validate_and_apply_preprocessing,
)
from exaflow.controller.services.api.analysis_request_validator import (
    _validate_parameters,
)
from exaflow.protos.worker import worker_pb2
from exaflow.worker import config as worker_config
from exaflow.worker.exareme3.udf import udf_service
from exaflow.worker_communication import AnalysisExecutionError
from exaflow.worker_communication import BadUserInput
from exaflow.worker_communication import CommonDataElement
from exaflow.worker_communication import InsufficientDataError
from tests.standalone_tests.fedloom.utils.dummy_agg_client import DummyAggClient
from tests.standalone_tests.fedloom.utils.simulated_agg_client import (
    AggregationCoordinator,
)
from tests.standalone_tests.fedloom.utils.simulated_agg_client import SimulatedAggClient

HANDLER_METADATA = {
    "batch": {
        "code": "batch",
        "label": "Batch",
        "sql_type": "int",
        "is_categorical": False,
    }
}


def metadata():
    return {
        "crp": {
            "code": "crp",
            "label": "CRP",
            "sql_type": "real",
            "is_categorical": False,
            "min": 0,
            "max": 100,
        }
    }


def parameters(**overrides):
    return {
        "new_column_names": ["crp__scaled"],
        **overrides,
    }


def inputdata():
    return Inputdata(data_model="test:0.1", datasets=["test"], variables=["crp"])


def scaler_step(params, variables=("crp",)):
    return {
        "name": "standard_scaler",
        "variables": list(variables) if isinstance(variables, tuple) else variables,
        "parameters": params,
    }


def scaler_steps(params, *, handler_variables, step_variables=("crp",)):
    return [
        {
            "name": "missing_values_handler",
            "variables": handler_variables,
            "parameters": {
                "strategies": {variable: "drop" for variable in handler_variables}
            },
        },
        scaler_step(params, step_variables),
    ]


def validate_request(
    params, *, variables=None, step_variables=("crp",), source_metadata=None
):
    variables = ["crp"] if variables is None else variables
    source_metadata = metadata() if source_metadata is None else source_metadata
    available_metadata = {**source_metadata, **HANDLER_METADATA}
    input_variables = [*variables, "batch"]
    request = AnalysisRequestDTO(
        inputdata={
            "data_model": "test:0.1",
            "datasets": ["test"],
            "variables": input_variables,
        },
        preprocessing=scaler_steps(
            params, handler_variables=input_variables, step_variables=step_variables
        ),
        algorithm={"name": "describe", "x": [], "y": variables, "parameters": {}},
    )
    prepared = _validate_and_apply_preprocessing(
        request,
        {
            "missing_values_handler": MissingValuesHandler.get_specification(),
            "standard_scaler": StandardScalerStep.get_specification(),
        },
        {
            name: CommonDataElement(**value)
            for name, value in available_metadata.items()
        },
    )
    return prepared.transformed_inputdata, prepared.transformed_cdes


@pytest.fixture(autouse=True)
def fixed_privacy_minimum(monkeypatch):
    monkeypatch.setattr(worker_config.privacy, "minimum_row_count", 10)


class CountingClient(DummyAggClient):
    calls = 0
    unregistered = False
    closed = False

    def sum(self, value):
        self.calls += 1
        return super().sum(value)

    def unregister(self):
        self.unregistered = True

    def close(self):
        self.closed = True


def run_scaler_request(monkeypatch, frame, client, *, check_min_rows=True):
    def downstream(data):
        return {"rows": len(data)}

    monkeypatch.setattr(udf_service, "_get_udf_or_raise", lambda _: downstream)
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
        lambda _: check_min_rows,
    )
    monkeypatch.setattr(
        udf_service.exareme3_registry, "aggregation_server_required", lambda _: False
    )
    return udf_service.run_udf(
        request_id="standard-scaler-test",
        udf_registry_key="standard-scaler-test",
        kw_args={},
        system_args=SimpleNamespace(
            context_id="standard-scaler-test",
            preprocessing=[scaler_step(parameters())],
            metadata=metadata(),
            inputdata=inputdata(),
            add_dataset_variable=False,
        ),
    )


def test_registration_and_inline_specification():
    assert exareme3_preprocessing_step_classes["standard_scaler"] is StandardScalerStep
    spec = StandardScalerStep.get_specification()
    assert set(spec.parameters) == {"new_column_names"}
    assert spec.variables.required
    assert spec.outputs.new_column_names_param == "new_column_names"
    assert len(spec.outputs.columns) == 1
    assert spec.outputs.columns[0].type.value == "real"
    assert spec.outputs.columns[0].stattype.value == "numerical"
    assert spec.outputs.columns[0].column_count_from_variables
    assert StandardScalerStep.aggregation_server_required()


def test_specification_dto_and_normal_request_validation():
    spec = StandardScalerStep.get_specification()
    serialized = _convert_transformer_specification_to_dto(spec).model_dump(mode="json")
    assert serialized["name"] == "standard_scaler"
    assert set(serialized["parameters"]) == {"new_column_names"}
    assert serialized["outputs"]["columns"][0]["type"] == "real"
    _validate_parameters(
        parameters=parameters(),
        parameters_specs=spec.parameters,
        inputdata=inputdata(),
        data_model_cdes={},
    )


@pytest.mark.parametrize("partition_at", [0, 13, 40])
def test_global_fit_preserves_source_and_metadata(partition_at):
    data = pd.DataFrame({"crp": np.linspace(2, 20, 40)})
    data.loc[2, "crp"] = np.nan
    data["dataset"] = "test"
    original = data.copy(deep=True)
    original_metadata = metadata()
    coordinator = AggregationCoordinator(2)

    def run_worker(worker_id, part):
        step = StandardScalerStep(variables=["crp"], params=parameters())
        step.validate_params(inputdata=inputdata(), metadata=original_metadata)
        try:
            return step.transform_data_and_metadata(
                data=part.copy(),
                metadata=original_metadata,
                agg_client=SimulatedAggClient(
                    worker_id=worker_id, coordinator=coordinator
                ),
            )
        except Exception as exc:
            coordinator.abort(exc)
            raise

    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = [
            executor.submit(run_worker, 0, data.iloc[:partition_at]),
            executor.submit(run_worker, 1, data.iloc[partition_at:]),
        ]
        results = [future.result(timeout=30) for future in futures]
    actual = pd.concat([frame for frame, _ in results])
    np.testing.assert_allclose(
        actual["crp__scaled"],
        ReferenceScaler().fit_transform(data[["crp"]])[:, 0],
        equal_nan=True,
    )
    pd.testing.assert_series_equal(actual["crp"], original["crp"])
    pd.testing.assert_frame_equal(data, original)
    assert original_metadata == metadata()
    for _, result_metadata in results:
        assert result_metadata["crp"] == original_metadata["crp"]
        assert result_metadata["crp__scaled"] == {
            "code": "crp__scaled",
            "label": "crp__scaled",
            "sql_type": "real",
            "is_categorical": False,
        }


@pytest.mark.parametrize("count", [1, 9, 10, 11])
def test_scaler_does_not_add_a_nonmissing_floor_to_worker_row_policy(count):
    frame = pd.DataFrame({"crp": list(np.arange(float(count))) + [np.nan] * 10})
    original = frame.copy(deep=True)
    client = CountingClient()
    result, _ = udf_service._apply_preprocessing_steps_to_data_and_metadata(
        data=frame,
        metadata=metadata(),
        preprocessing=[scaler_step(parameters())],
        agg_client=client,
    )
    assert client.calls == 3
    assert not client.unregistered
    pd.testing.assert_series_equal(result["crp"], original["crp"])
    np.testing.assert_allclose(
        result["crp__scaled"],
        ReferenceScaler().fit_transform(original)[:, 0],
        equal_nan=True,
    )


def test_scaler_rejects_a_small_participant_even_when_udf_opts_out(monkeypatch):
    frame = pd.DataFrame({"crp": np.arange(9.0)})
    original = frame.copy(deep=True)
    client = CountingClient()
    with pytest.raises(InsufficientDataError, match="minimum required is 10"):
        run_scaler_request(monkeypatch, frame, client, check_min_rows=False)
    assert client.calls == 0
    assert client.unregistered
    assert client.closed
    pd.testing.assert_frame_equal(frame, original)

    eligible = CountingClient()
    assert run_scaler_request(
        monkeypatch,
        pd.DataFrame({"crp": np.arange(10.0)}),
        eligible,
        check_min_rows=False,
    ) == {"rows": 10}
    assert eligible.calls == 3


@pytest.mark.parametrize(
    "value,target,reason",
    [
        (np.nan, BadUserInput, FedErrorReason.NUMERICAL_FEATURE_OBSERVATIONS_REQUIRED),
        (np.inf, BadUserInput, FedErrorReason.NUMERICAL_INPUT_INFINITE),
        (
            [-1e155, 1e155] * 5,
            AnalysisExecutionError,
            FedErrorReason.STANDARD_SCALER_STATISTICS_INVALID,
        ),
        (
            1e308,
            AnalysisExecutionError,
            FedErrorReason.STANDARD_SCALER_STATISTICS_INVALID,
        ),
    ],
)
def test_scaler_errors_use_worker_translation_and_cleanup(
    monkeypatch, value, target, reason
):
    frame = pd.DataFrame({"crp": value if isinstance(value, list) else [value] * 10})
    client = CountingClient()
    with np.errstate(over="ignore", invalid="ignore"):
        with pytest.raises(target) as caught:
            run_scaler_request(monkeypatch, frame, client)
    assert caught.value.__cause__.reason is reason
    assert client.unregistered
    assert client.closed
    # The same execution path remains usable after failure.
    following = CountingClient()
    assert run_scaler_request(
        monkeypatch, pd.DataFrame({"crp": np.arange(10.0)}), following
    ) == {"rows": 10}
    assert following.closed
    assert not following.unregistered


@pytest.mark.parametrize("small_group", ["small", None])
def test_scaler_uses_worker_policy_without_silently_excluding_small_datasets(
    small_group,
):
    # Twelve participant rows pass the common floor even though one dataset has two.
    frame = pd.DataFrame(
        {
            "dataset": [small_group] * 2 + ["large"] * 10,
            "crp": [100.0, 200.0] + list(np.arange(10.0)),
        }
    )
    original = frame.copy(deep=True)
    client = CountingClient()
    result, _ = udf_service._apply_preprocessing_steps_to_data_and_metadata(
        data=frame,
        metadata=metadata(),
        preprocessing=[scaler_step(parameters())],
        agg_client=client,
    )
    assert client.calls == 3
    assert len(result) == len(original)
    np.testing.assert_allclose(
        result["crp__scaled"], ReferenceScaler().fit_transform(original[["crp"]])[:, 0]
    )
    pd.testing.assert_frame_equal(result[original.columns], original)


def test_zero_contribution_group_is_allowed_without_dropping_rows():
    frame = pd.DataFrame(
        {
            "dataset": ["missing"] * 10 + ["large"] * 10,
            "crp": [np.nan] * 10 + list(np.arange(10.0)),
        }
    )
    original = frame.copy(deep=True)
    result, _ = StandardScalerStep(
        variables=["crp"], params=parameters()
    ).transform_data_and_metadata(
        data=frame, metadata=metadata(), agg_client=DummyAggClient()
    )
    assert len(result) == len(original)
    pd.testing.assert_series_equal(result["crp"], original["crp"])
    np.testing.assert_allclose(
        result["crp__scaled"],
        ReferenceScaler().fit_transform(original[["crp"]])[:, 0],
        equal_nan=True,
    )


@pytest.mark.parametrize(
    "names", [None, [], ["a", "b"], [""], ["  "], ["crp"], "scaled", [1]]
)
def test_output_contract_rejects_invalid_names(names):
    with pytest.raises(BadUserInput):
        validate_request(parameters(new_column_names=names))


@pytest.mark.parametrize(
    "source, error",
    [
        (None, ValidationError),
        ("crp", ValidationError),
        ([], ValidationError),
        ([1], ValidationError),
        (["absent"], BadUserInput),
        ([""], BadUserInput),
        (["crp", "crp"], BadUserInput),
    ],
)
def test_invalid_source_rejected(source, error):
    with pytest.raises(error):
        validate_request(parameters(), step_variables=source)


@pytest.mark.parametrize(
    "updates",
    [
        {"sql_type": "text"},
        {"is_categorical": True},
        {"sql_type": "int", "is_categorical": True},
    ],
)
def test_nonnumerical_source_rejected(updates):
    changed = deepcopy(metadata())
    changed["crp"].update(updates)
    with pytest.raises(BadUserInput, match="of preprocessing input"):
        validate_request(parameters(), source_metadata=changed)


def test_integer_constant_source_creates_real_output_without_changing_source():
    source_metadata = metadata()
    source_metadata["crp"]["sql_type"] = "int"
    original_metadata = deepcopy(source_metadata)
    frame = pd.DataFrame({"crp": [5] * 10})
    source = frame["crp"].copy()
    step = StandardScalerStep(variables=["crp"], params=parameters())
    step.validate_params(inputdata=inputdata(), metadata=source_metadata)
    result, result_metadata = step.transform_data_and_metadata(
        data=frame, metadata=source_metadata, agg_client=DummyAggClient()
    )
    np.testing.assert_array_equal(result["crp__scaled"], np.zeros(10))
    assert pd.api.types.is_float_dtype(result["crp__scaled"])
    pd.testing.assert_series_equal(result["crp"], source)
    assert result_metadata["crp"] == original_metadata["crp"]
    assert result_metadata["crp__scaled"]["sql_type"] == "real"
    assert source_metadata == original_metadata


@pytest.mark.parametrize(
    "extra",
    [
        {"recipe": {}},
        {"minimum_row_count": 1},
        {"source_variable": "crp"},
        {"n_variables": 1},
    ],
)
def test_controller_rejects_unsupported_parameters(extra):
    with pytest.raises(BadUserInput, match="does not exist"):
        _validate_parameters(
            parameters=parameters(**extra),
            parameters_specs=StandardScalerStep.get_specification().parameters,
            inputdata=inputdata(),
            data_model_cdes={},
        )


def test_variables_and_declared_aggregation_requirement():
    step = StandardScalerStep(variables=["crp"], params=parameters())
    assert step.transform_variables(variables=["crp"]) == ["crp", "crp__scaled"]
    assert udf_service._preprocessing_requires_aggregation_server(
        [scaler_step(parameters())]
    )


def test_real_worker_preprocessing_loop_forwards_derived_column():
    data = pd.DataFrame(
        {
            "crp": [*np.linspace(2, 20, 39), 100.0],
            "batch": [None] + [1] * 39,
            "untouched": [f"subject_{i}" for i in range(40)],
        },
        index=range(3, 83, 2),
    )
    original = data.copy()
    survivors = original.dropna(subset=["batch"])
    q1, q3 = survivors["crp"].quantile([0.25, 0.75])
    expected_crp = survivors["crp"].clip(q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1))
    result, result_metadata = (
        udf_service._apply_preprocessing_steps_to_data_and_metadata(
            data=data,
            metadata={**metadata(), **HANDLER_METADATA},
            preprocessing=[
                {
                    "name": "missing_values_handler",
                    "variables": list(original.columns),
                    "parameters": {
                        "strategies": {name: "drop" for name in original.columns}
                    },
                },
                {
                    "name": "outlier_winsorizer",
                    "variables": ["crp"],
                    "parameters": {"strategies": {"crp": "iqr"}},
                },
                scaler_step(parameters()),
                scaler_step(parameters(new_column_names=["second"]), ["crp__scaled"]),
            ],
            agg_client=DummyAggClient(),
        )
    )
    np.testing.assert_allclose(result["second"], result["crp__scaled"], atol=1e-14)
    pd.testing.assert_series_equal(result["crp"], expected_crp)
    pd.testing.assert_frame_equal(
        result[["batch", "untouched"]], survivors[["batch", "untouched"]]
    )
    assert list(result.columns) == [*original.columns, "crp__scaled", "second"]
    assert result_metadata["second"]["sql_type"] == "real"


@pytest.mark.parametrize("count", [1, 2, 3])
@pytest.mark.parametrize("partition_at", [11, 13, 30])
def test_multiple_sources_preserve_order_and_values_across_workers(count, partition_at):
    frame = pd.DataFrame(
        {
            "crp": np.linspace(2, 20, 40),
            "age": np.arange(40.0) + 100,
            "constant": np.full(40, 5),
            "dataset": ["test"] * 40,
            "batch": np.ones(40, dtype=int),
        }
    )
    frame.loc[2, "crp"] = np.nan
    selected = ["crp", "age", "constant"][:count]
    sources = list(reversed(selected))
    names = [f"derived_{i}" for i in range(count)]
    original = frame.copy(deep=True)
    source_metadata = {
        source: {**metadata()["crp"], "code": source, "label": source}
        for source in selected
    }
    params = parameters(new_column_names=names)
    inputdata_result, cdes = validate_request(
        params,
        variables=selected,
        step_variables=sources,
        source_metadata=source_metadata,
    )
    assert inputdata_result.variables == [*selected, "batch", *names]
    coordinator = AggregationCoordinator(2)

    def run_worker(worker_id, part):
        try:
            request = worker_pb2.RunUdfRequest()
            ParseDict(
                {
                    "preprocessing": scaler_steps(
                        params,
                        handler_variables=[*selected, "batch"],
                        step_variables=sources,
                    )
                },
                request.system_args,
            )
            transported = MessageToDict(
                request.system_args, preserving_proto_field_name=True
            )
            return udf_service._apply_preprocessing_steps_to_data_and_metadata(
                data=part.copy(),
                metadata=deepcopy({**source_metadata, **HANDLER_METADATA}),
                preprocessing=transported["preprocessing"],
                agg_client=SimulatedAggClient(
                    worker_id=worker_id, coordinator=coordinator
                ),
            )
        except Exception as exc:
            coordinator.abort(exc)
            raise

    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = [
            executor.submit(run_worker, 0, frame.iloc[:partition_at]),
            executor.submit(run_worker, 1, frame.iloc[partition_at:]),
        ]
        results = [future.result(timeout=30) for future in futures]
    actual = pd.concat([result for result, _ in results])
    cleaned = original.dropna(subset=[*selected, "batch"])
    np.testing.assert_allclose(
        actual[names],
        ReferenceScaler().fit_transform(cleaned[sources]),
    )
    pd.testing.assert_frame_equal(actual[original.columns], cleaned)
    pd.testing.assert_frame_equal(frame, original)
    assert list(actual.columns) == list(original.columns) + names
    for _, result_metadata in results:
        assert {key: result_metadata[key] for key in selected} == source_metadata
        for name in names:
            assert result_metadata[name]["sql_type"] == cdes[name].sql_type == "real"


def test_controller_checks_output_namespace_including_unselected_dataset():
    full_metadata = {
        **metadata(),
        "dataset": {
            "code": "dataset",
            "label": "Dataset",
            "sql_type": "text",
            "is_categorical": True,
            "enumerations": {"test": "Test"},
        },
    }
    with pytest.raises(BadUserInput, match="already exists"):
        validate_request(
            parameters(new_column_names=["dataset"]), source_metadata=full_metadata
        )


def test_controller_rejects_duplicate_sources_with_matching_output_count():
    with pytest.raises(BadUserInput, match="duplicate variables"):
        validate_request(
            parameters(new_column_names=["a", "b"]), step_variables=["crp", "crp"]
        )


def test_describe_retains_its_own_small_group_masking_after_scaling():
    data, _ = udf_service._apply_preprocessing_steps_to_data_and_metadata(
        data=pd.DataFrame(
            {"crp": [42.0, *np.arange(10.0)], "dataset": ["small", *(["large"] * 10)]}
        ),
        metadata=metadata(),
        preprocessing=[scaler_step(parameters())],
        agg_client=DummyAggClient(),
    )
    report = Describe(DummyAggClient()).describe(
        data=data,
        numerical_vars=["crp", "crp__scaled"],
        nominal_vars=[],
        min_row_count=10,
        nominal_levels={},
        group_column="dataset",
    )
    records = {(rec["group"], rec["variable"]): rec["data"] for rec in report.recs}
    for variable in ("crp", "crp__scaled"):
        assert records["small", variable] is None
        assert records["large", variable]["num_dtps"] == 10
