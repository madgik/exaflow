import contextlib
import logging
from types import SimpleNamespace

import grpc
import pandas as pd
import pytest

from exaflow.algorithms import specifications as specs
from exaflow.algorithms.exareme3.missing_values.missing_values_handler import (
    MissingValuesHandler,
)
from exaflow.algorithms.exareme3.statistics.fisher_exact import fisher_exact_local_step
from exaflow.algorithms.exareme3.utils.preprocessing_step import PreprocessingStep
from exaflow.algorithms.exareme3.utils.registry import get_udf_registry_key
from exaflow.algorithms.fedloom.exceptions import FedError
from exaflow.algorithms.fedloom.exceptions import FedErrorReason
from exaflow.algorithms.fedloom.exceptions import FedObservationError
from exaflow.algorithms.fedloom.exceptions import FedStateError
from exaflow.algorithms.fedloom.exceptions import FedTypeError
from exaflow.algorithms.fedloom.exceptions import FedValueError
from exaflow.algorithms.fedloom.model_selection.cross_validation.splitter_kfold import (
    KFoldSplitter,
)
from exaflow.worker.exareme3 import data_preparation
from exaflow.worker.exareme3 import udf_service
from exaflow.worker_communication import AnalysisExecutionError
from exaflow.worker_communication import BadUserInput
from exaflow.worker_communication import InsufficientDataError
from tests.standalone_tests.fedloom.utils.dummy_agg_client import DummyAggClient


class _DummyAggClient(DummyAggClient):
    def __init__(self):
        self.unregistered = False
        self.closed = False
        self.cleanup_calls = []

    def unregister(self):
        self.unregistered = True
        self.cleanup_calls.append("unregister")

    def close(self):
        self.closed = True
        self.cleanup_calls.append("close")


class _UnreachableServerError(grpc.RpcError):
    def code(self):
        return grpc.StatusCode.UNAVAILABLE

    def details(self):
        return "aggregation server unreachable"


class _FailingUnregisterAggClient(_DummyAggClient):
    def unregister(self):
        super().unregister()
        raise _UnreachableServerError()


class _BaseStep:
    check_min_rows = False
    row_effect = data_preparation.PreprocessingRowEffect.PRESERVE
    updated_variables = []

    @classmethod
    def required_input_variables(cls):
        return []

    @property
    def output_metadata(self):
        return {}

    def __init__(self, *, variables, params):
        self._params = params

    @classmethod
    def aggregation_server_required(cls):
        return False


class _DropAllStep(_BaseStep):
    row_effect = data_preparation.PreprocessingRowEffect.FILTER

    def transform_data_and_metadata(self, *, data, metadata, agg_client=None):
        return data.iloc[0:0], metadata


class _ColumnWritingStep(_BaseStep):
    @property
    def updated_variables(self):
        return ["x"] if self._params["column"] == "x" else []

    @property
    def output_metadata(self):
        return {} if self.updated_variables else {"derived": {"sql_type": "real"}}

    def transform_data_and_metadata(self, *, data, metadata, agg_client=None):
        result = data.assign(**{self._params["column"]: self._params["value"]})
        return result, {**metadata, **self.output_metadata}


class _FirstOrderedStep(_BaseStep):
    def transform_data_and_metadata(self, *, data, metadata, agg_client=None):
        self._params["calls"].append("first")
        return data, metadata


class _CheckedStep(_FirstOrderedStep):
    @property
    def check_min_rows(self):
        return True


class _SecondOrderedStep(_BaseStep):
    def transform_data_and_metadata(self, *, data, metadata, agg_client=None):
        self._params["calls"].append("second")
        return data, metadata


class _AggAwareStep(_BaseStep):
    @classmethod
    def aggregation_server_required(cls):
        return True

    def transform_data_and_metadata(self, *, data, metadata, agg_client):
        self._params["received_client"].append(agg_client)
        return data, metadata


class _BadInputStep(_BaseStep):
    def transform_data_and_metadata(self, *, data, metadata, agg_client=None):
        raise FedValueError(
            FedErrorReason.NUMERIC_VALUES_REQUIRED, input_name="Preprocessing input"
        )


class _BaseTransformAggStep(PreprocessingStep):
    def __init__(self, *, variables, params):
        super().__init__(variables=variables, params=params)

    @classmethod
    def get_specification(cls) -> specs.PreprocessingStepSpecification:
        return specs.PreprocessingStepSpecification(
            name="base_transform_agg",
            desc="test",
            documentation="test",
            label="test",
            enabled=True,
            variables=specs.PreprocessingVariableSpecification(
                label="Variables",
                desc="Variables to transform.",
                types=[specs.StatType.DISCRETE],
                required=True,
            ),
            components=[specs.ComponentType.AGGREGATION_SERVER],
        )

    def validate_params(self, *, inputdata, metadata):
        pass

    def transform_variables(self, *, variables):
        return variables

    def transform_metadata(self, *, metadata):
        return metadata

    def transform_data(self, *, data, agg_client):
        self._params["received_client"].append(agg_client)
        return data


class _NoAggSpecStep(_BaseTransformAggStep):
    @classmethod
    def get_specification(cls) -> specs.PreprocessingStepSpecification:
        return specs.PreprocessingStepSpecification(
            name="no_agg",
            desc="test",
            documentation="test",
            label="test",
            enabled=True,
            variables=specs.PreprocessingVariableSpecification(
                label="Variables",
                desc="Variables to transform.",
                types=[specs.StatType.DISCRETE],
                required=True,
            ),
        )


def test_check_min_rows_uses_pandas_row_count(monkeypatch):
    monkeypatch.setattr(data_preparation.worker_config.privacy, "minimum_row_count", 3)
    data = pd.DataFrame({"x": [1, 2]})

    with pytest.raises(InsufficientDataError, match="minimum required is 3"):
        data_preparation.check_min_rows_or_raise(
            data=data,
            check_min_rows=True,
        )


def test_apply_preprocessing_checks_only_the_opted_in_step(monkeypatch):
    monkeypatch.setattr(data_preparation.worker_config.privacy, "minimum_row_count", 1)
    monkeypatch.setattr(
        data_preparation,
        "exareme3_preprocessing_step_classes",
        {"drop_all": _DropAllStep, "checked": _CheckedStep},
    )
    data = pd.DataFrame({"x": [1, 2]})
    calls = []

    with pytest.raises(InsufficientDataError, match="minimum required is 1"):
        data_preparation._apply_preprocessing_steps_to_data_and_metadata(
            data=data,
            metadata={"x": {"type": "continuous"}},
            preprocessing=[
                {"name": "drop_all", "variables": ["x"], "parameters": {}},
                {"name": "checked", "variables": ["x"], "parameters": {"calls": calls}},
            ],
            agg_client=None,
        )

    assert calls == []


def test_apply_preprocessing_uses_request_order(monkeypatch):
    calls = []
    monkeypatch.setattr(
        data_preparation,
        "exareme3_preprocessing_step_classes",
        {"first": _FirstOrderedStep, "second": _SecondOrderedStep},
    )

    data_preparation._apply_preprocessing_steps_to_data_and_metadata(
        data=pd.DataFrame({"x": [1, 2]}),
        metadata={"x": {"type": "continuous"}},
        preprocessing=[
            {"name": "second", "variables": ["x"], "parameters": {"calls": calls}},
            {"name": "first", "variables": ["x"], "parameters": {"calls": calls}},
        ],
        agg_client=None,
    )

    assert calls == ["second", "first"]


@pytest.mark.parametrize("column", ["derived", "x"])
def test_apply_preprocessing_rejects_missing_values_in_written_columns(
    monkeypatch, column
):
    monkeypatch.setitem(
        data_preparation.exareme3_preprocessing_step_classes,
        "write",
        _ColumnWritingStep,
    )
    data = pd.DataFrame({"x": [1, 2]})

    with pytest.raises(
        AnalysisExecutionError,
        match=rf"'write' produced missing values in columns: \['{column}'\]",
    ):
        data_preparation._apply_preprocessing_steps_to_data_and_metadata(
            data=data,
            metadata={},
            preprocessing=[
                {
                    "name": "write",
                    "variables": ["x"],
                    "parameters": {"column": column, "value": pd.NA},
                }
            ],
            agg_client=None,
        )

    pd.testing.assert_frame_equal(data, pd.DataFrame({"x": [1, 2]}))


def test_apply_preprocessing_preserves_missing_values_in_unwritten_columns(monkeypatch):
    monkeypatch.setitem(
        data_preparation.exareme3_preprocessing_step_classes,
        "write",
        _ColumnWritingStep,
    )
    data = pd.DataFrame({"x": [1, 2], "selected": [None, "known"], "other": None})
    expected = data.assign(derived=3)

    result, _ = data_preparation._apply_preprocessing_steps_to_data_and_metadata(
        data=data,
        metadata={},
        preprocessing=[
            {
                "name": "write",
                "variables": ["x", "selected"],
                "parameters": {"column": "derived", "value": 3},
            }
        ],
        agg_client=None,
    )

    pd.testing.assert_frame_equal(result, expected)


def test_preprocessing_step_base_detects_aggregation_server_component():
    assert _BaseTransformAggStep.aggregation_server_required() is True
    assert _NoAggSpecStep.aggregation_server_required() is False


def test_apply_preprocessing_passes_agg_client_only_to_steps_that_accept_it(
    monkeypatch,
):
    received_client = []
    agg_client = _DummyAggClient()
    monkeypatch.setattr(
        data_preparation,
        "exareme3_preprocessing_step_classes",
        {
            "first": _FirstOrderedStep,
            "agg_aware": _AggAwareStep,
        },
    )

    data_preparation._apply_preprocessing_steps_to_data_and_metadata(
        data=pd.DataFrame({"x": [1, 2]}),
        metadata={"x": {"type": "continuous"}},
        preprocessing=[
            {"name": "first", "variables": ["x"], "parameters": {"calls": []}},
            {
                "name": "agg_aware",
                "variables": ["x"],
                "parameters": {"received_client": received_client},
            },
        ],
        agg_client=agg_client,
    )

    assert received_client == [agg_client]


def test_base_transform_data_and_metadata_passes_agg_client_to_transform_data():
    received_client = []
    agg_client = _DummyAggClient()
    step = _BaseTransformAggStep(
        variables=["x"], params={"received_client": received_client}
    )

    data, _ = step.transform_data_and_metadata(
        data=pd.DataFrame({"x": [1, 2]}),
        metadata={"x": {"type": "continuous"}},
        agg_client=agg_client,
    )

    assert list(data["x"]) == [1, 2]
    assert received_client == [agg_client]


def test_preprocessing_requirement_can_create_client_for_non_aggregation_udf(
    monkeypatch,
):
    created_clients = []

    class _CreatedAggClient(_DummyAggClient):
        def __init__(
            self,
            request_id,
            context_id,
            aggregator_dns=None,
            max_message_mb=None,
            timeout=None,
        ):
            super().__init__()
            self.request_id = request_id
            self.context_id = context_id
            self.aggregator_dns = aggregator_dns
            created_clients.append(self)

    monkeypatch.setattr(data_preparation, "AggregationClient", _CreatedAggClient)
    monkeypatch.setattr(
        data_preparation,
        "exareme3_preprocessing_step_classes",
        {"agg_aware": _AggAwareStep},
    )

    client = data_preparation.create_aggregation_client_if_required(
        context_id="test-context",
        request_id="req",
        requires_aggregation=False,
        preprocessing=[{"name": "agg_aware", "variables": ["x"], "parameters": {}}],
    )

    assert client is created_clients[0]
    assert client.request_id == "req"
    assert client.context_id == "test-context"


def test_execute_udf_does_not_pass_preprocessing_only_agg_client_to_udf():
    def udf(data):
        return {"rows": len(data)}

    result = udf_service._execute_udf(
        udf=udf,
        kw_args={},
        data=pd.DataFrame({"x": [1, 2]}),
        metadata={"x": {"type": "continuous"}},
        agg_client=_DummyAggClient(),
        inject_agg_client=False,
    )

    assert result == {"rows": 2}


def test_execute_udf_passes_fixed_agg_client_name_to_aggregation_udf():
    agg_client = _DummyAggClient()

    def udf(data, agg_client):
        return {"rows": len(data), "agg_client": agg_client}

    result = udf_service._execute_udf(
        udf=udf,
        kw_args={},
        data=pd.DataFrame({"x": [1, 2]}),
        metadata={"x": {"type": "continuous"}},
        agg_client=agg_client,
        inject_agg_client=True,
    )

    assert result == {"rows": 2, "agg_client": agg_client}


def test_run_udf_converts_preprocessing_bad_input_to_bad_user_input(monkeypatch):
    agg_client = _DummyAggClient()
    monkeypatch.setattr(data_preparation.worker_config.privacy, "minimum_row_count", 1)

    def udf(data):
        return {"rows": len(data)}

    monkeypatch.setattr(udf_service, "_get_udf_or_raise", lambda _: udf)
    monkeypatch.setattr(
        udf_service,
        "_wrap_udf_with_lazy_aggregation_if_enabled",
        lambda _, udf: udf,
    )
    monkeypatch.setattr(
        data_preparation,
        "create_aggregation_client_if_required",
        lambda **_: agg_client,
    )
    monkeypatch.setattr(
        data_preparation,
        "load_algorithm_arrow_table",
        lambda **_: pd.DataFrame({"x": [1, 2]}),
    )
    monkeypatch.setattr(
        data_preparation,
        "exareme3_preprocessing_step_classes",
        {"bad_input": _BadInputStep},
    )
    system_args = SimpleNamespace(
        context_id="test-context",
        preprocessing=[{"name": "bad_input", "variables": ["x"], "parameters": {}}],
        metadata={"x": {"type": "continuous"}},
        inputdata=None,
        add_dataset_variable=False,
    )

    with pytest.raises(BadUserInput, match="Preprocessing input must contain numeric"):
        udf_service.run_udf(
            request_id="req",
            udf_registry_key="udf",
            kw_args={},
            system_args=system_args,
        )

    assert agg_client.unregistered is True
    assert agg_client.closed is True


def test_fisher_shape_error_reports_category_requirement_and_unregisters(monkeypatch):
    data = pd.DataFrame({"factor": [0, 0, 0], "outcome": [0, 1, 0]})
    agg_client = _DummyAggClient()
    monkeypatch.setattr(
        data_preparation.worker_config.privacy, "minimum_row_count", len(data)
    )
    monkeypatch.setattr(
        data_preparation, "load_algorithm_arrow_table", lambda **_: data
    )
    monkeypatch.setattr(
        data_preparation,
        "create_aggregation_client_if_required",
        lambda **_: agg_client,
    )
    system_args = SimpleNamespace(
        context_id="test-context",
        preprocessing=[],
        metadata={
            name: {"type": "binary", "enumerations": {0: "No", 1: "Yes"}}
            for name in data.columns
        },
        inputdata=None,
        add_dataset_variable=False,
    )

    with pytest.raises(BadUserInput) as exc_info:
        udf_service.run_udf(
            request_id="req",
            udf_registry_key=get_udf_registry_key(fisher_exact_local_step),
            kw_args={"factor": "factor", "outcome": "outcome"},
            system_args=system_args,
        )

    assert str(exc_info.value) == (
        "Fisher's Exact Test requires exactly two observed categories in each "
        "variable. Choose two variables that meet this requirement in the "
        "selected data."
    )
    assert isinstance(exc_info.value.__cause__, FedError)
    assert agg_client.unregistered is True
    assert agg_client.closed is True


@pytest.mark.parametrize("unregister_fails", [False, True])
def test_fold_error_translates_without_logging_local_count(
    monkeypatch, caplog, unregister_fails
):
    agg_client = (
        _FailingUnregisterAggClient() if unregister_fails else _DummyAggClient()
    )

    def udf(data):
        return list(KFoldSplitter(n_splits=8).split_indices(len(data)))

    monkeypatch.setattr(data_preparation.worker_config.privacy, "minimum_row_count", 1)
    monkeypatch.setattr(udf_service, "_get_udf_or_raise", lambda _: udf)
    monkeypatch.setattr(
        udf_service, "_wrap_udf_with_lazy_aggregation_if_enabled", lambda _, udf: udf
    )
    monkeypatch.setattr(
        data_preparation,
        "create_aggregation_client_if_required",
        lambda **_: agg_client,
    )
    monkeypatch.setattr(
        data_preparation,
        "load_algorithm_arrow_table",
        lambda **_: pd.DataFrame({"x": range(7)}),
    )
    monkeypatch.setattr(udf_service, "get_logger", lambda: logging.getLogger(__name__))
    system_args = SimpleNamespace(
        context_id="test-context",
        preprocessing=[],
        metadata={},
        inputdata=None,
        add_dataset_variable=False,
    )

    with caplog.at_level(logging.INFO), pytest.raises(BadUserInput) as exc_info:
        udf_service.run_udf(
            request_id="req",
            udf_registry_key="udf",
            kw_args={},
            system_args=system_args,
        )

    assert str(exc_info.value) == (
        "There are too few usable observations for the requested number of folds. "
        "Reduce the number of folds or adjust the filters."
    )
    cause = exc_info.value.__cause__
    assert isinstance(cause, FedError)
    assert cause.reason is FedErrorReason.INSUFFICIENT_FOLD_SAMPLES
    assert "(7)" in str(cause)
    assert str(cause) not in caplog.text
    assert str(exc_info.value) in caplog.text
    assert agg_client.unregistered is True
    assert agg_client.closed is True


def _raise_value_error(data):
    raise ValueError("udf failed")


@pytest.mark.parametrize(
    "error, target",
    [
        (FedStateError(FedErrorReason.MODEL_NOT_FITTED), RuntimeError),
        (FedTypeError(FedErrorReason.NUMPY_ARRAY_REQUIRED), TypeError),
        (
            FedValueError(FedErrorReason.LOGISTIC_CONVERGENCE_FAILED),
            AnalysisExecutionError,
        ),
        (
            FedValueError(
                FedErrorReason.ARRAY_DIMENSIONS_INVALID,
                input_name="Transformer output",
                ranks="2",
            ),
            ValueError,
        ),
        (
            AnalysisExecutionError("Analysis could not complete."),
            AnalysisExecutionError,
        ),
        (
            FedObservationError(
                FedErrorReason.OUTLIER_OBSERVATIONS_INSUFFICIENT,
                variable="v",
                num_dtps=2,
                min_row_count=3,
            ),
            InsufficientDataError,
        ),
    ],
)
def test_shared_boundary_translates_all_fed_error_types_and_cleans_up(
    monkeypatch, caplog, error, target
):
    agg_client = _DummyAggClient()

    def udf(data):
        raise error

    monkeypatch.setattr(data_preparation.worker_config.privacy, "minimum_row_count", 1)
    monkeypatch.setattr(udf_service, "_get_udf_or_raise", lambda _: udf)
    monkeypatch.setattr(
        udf_service, "_wrap_udf_with_lazy_aggregation_if_enabled", lambda _, udf: udf
    )
    monkeypatch.setattr(
        data_preparation,
        "create_aggregation_client_if_required",
        lambda **_: agg_client,
    )
    monkeypatch.setattr(
        data_preparation,
        "load_algorithm_arrow_table",
        lambda **_: pd.DataFrame({"x": [1, 2]}),
    )
    monkeypatch.setattr(udf_service, "get_logger", lambda: logging.getLogger(__name__))
    system_args = SimpleNamespace(
        context_id="test-context",
        preprocessing=[],
        metadata={},
        inputdata=None,
        add_dataset_variable=False,
    )

    with caplog.at_level(logging.INFO), pytest.raises(target) as exc_info:
        udf_service.run_udf(
            request_id="req",
            udf_registry_key="udf",
            kw_args={},
            system_args=system_args,
        )

    assert type(exc_info.value) is target
    expected_message = (
        "Logistic regression could not converge to a stable solution."
        if isinstance(error, FedError)
        and error.reason is FedErrorReason.LOGISTIC_CONVERGENCE_FAILED
        else str(error)
    )
    assert str(exc_info.value) == expected_message
    if isinstance(error, FedError):
        assert exc_info.value.__cause__ is error
    else:
        assert exc_info.value is error
    assert agg_client.unregistered is True
    assert agg_client.closed is True
    if target is InsufficientDataError:
        assert str(error) not in caplog.text


@pytest.mark.parametrize(
    "udf, expectation",
    [
        (lambda data: {"rows": len(data)}, contextlib.nullcontext()),
        (_raise_value_error, pytest.raises(ValueError, match="udf failed")),
    ],
    ids=["success", "udf_error"],
)
def test_run_udf_closes_agg_client_without_unregistering(monkeypatch, udf, expectation):
    agg_client = _DummyAggClient()
    monkeypatch.setattr(data_preparation.worker_config.privacy, "minimum_row_count", 1)
    monkeypatch.setattr(udf_service, "_get_udf_or_raise", lambda _: udf)
    monkeypatch.setattr(
        udf_service,
        "_wrap_udf_with_lazy_aggregation_if_enabled",
        lambda _, udf: udf,
    )
    monkeypatch.setattr(
        data_preparation,
        "create_aggregation_client_if_required",
        lambda **_: agg_client,
    )
    monkeypatch.setattr(
        data_preparation,
        "load_algorithm_arrow_table",
        lambda **_: pd.DataFrame({"x": [1, 2]}),
    )
    system_args = SimpleNamespace(
        context_id="test-context",
        preprocessing=[],
        metadata={"x": {"type": "continuous"}},
        inputdata=None,
        add_dataset_variable=False,
    )

    with expectation:
        udf_service.run_udf(
            request_id="req",
            udf_registry_key="udf",
            kw_args={},
            system_args=system_args,
        )

    assert agg_client.closed is True
    assert agg_client.unregistered is False


@pytest.mark.parametrize("unregister_fails", [False, True])
@pytest.mark.parametrize(
    "preprocessing, minimum_row_count, expected_error, message",
    [
        ([], 3, InsufficientDataError, "minimum required is 3"),
        (
            [
                {
                    "name": "missing_values_handler",
                    "variables": ["x"],
                    "parameters": {"strategies": {"x": "mean"}},
                }
            ],
            2,
            InsufficientDataError,
            "has only missing values",
        ),
        (
            [{"name": "bad_input", "variables": ["x"], "parameters": {}}],
            1,
            BadUserInput,
            None,
        ),
    ],
    ids=["minimum_rows", "imputation", "bad_input"],
)
def test_run_udf_unregisters_once_before_closing_on_error(
    monkeypatch,
    preprocessing,
    minimum_row_count,
    expected_error,
    message,
    unregister_fails,
):
    agg_client = (
        _FailingUnregisterAggClient() if unregister_fails else _DummyAggClient()
    )
    monkeypatch.setattr(
        data_preparation.worker_config.privacy, "minimum_row_count", minimum_row_count
    )
    monkeypatch.setattr(udf_service, "_get_udf_or_raise", lambda _: lambda data: {})
    monkeypatch.setattr(
        udf_service,
        "_wrap_udf_with_lazy_aggregation_if_enabled",
        lambda _, udf: udf,
    )
    monkeypatch.setattr(
        data_preparation,
        "create_aggregation_client_if_required",
        lambda **_: agg_client,
    )
    monkeypatch.setattr(
        data_preparation,
        "load_algorithm_arrow_table",
        lambda **_: pd.DataFrame({"x": [None, None]}),
    )
    monkeypatch.setattr(
        data_preparation,
        "exareme3_preprocessing_step_classes",
        {"bad_input": _BadInputStep, "missing_values_handler": MissingValuesHandler},
    )
    system_args = SimpleNamespace(
        context_id="test-context",
        preprocessing=preprocessing,
        metadata={"x": {"type": "continuous"}},
        inputdata=None,
        add_dataset_variable=False,
    )

    with pytest.raises(expected_error, match=message):
        udf_service.run_udf(
            request_id="req",
            udf_registry_key="udf",
            kw_args={},
            system_args=system_args,
        )

    assert agg_client.cleanup_calls == ["unregister", "close"]


def test_udf_service_has_no_text_bridge_and_preserves_integer_dtypes():
    import pyarrow as pa

    from exaflow.algorithms.exareme3.feature_engineering.nominal_column_creator import (
        NominalColumnCreator,
    )

    assert not hasattr(udf_service, "integer_codes_to_text")
    assert not hasattr(udf_service, "INTEGER_CODED_COLUMNS")

    table = pa.table(
        {
            "flag": pa.array([0, 1, None, 1], type=pa.int32()),
            "age": pa.array([50.0, 82.0, 60.0, 90.0], type=pa.float64()),
        }
    )
    metadata = {
        "flag": {
            "type": "binary",
            "enumerations": {0: "No", 1: "Yes"},
        },
        "age": {"type": "continuous"},
    }
    preprocessing = [
        {
            "name": NominalColumnCreator.get_specification().name,
            "variables": ["flag", "age"],
            "parameters": {
                "new_column_names": ["risk_group"],
                "strategy": "filter_rules",
                "rules": {
                    "high": {
                        "condition": "AND",
                        "rules": [
                            {"id": "flag", "operator": "equal", "value": 1},
                            {"id": "age", "operator": "greater_or_equal", "value": 80},
                        ],
                    }
                },
                "default_enumeration": "other",
            },
        }
    ]

    data, transformed_metadata = (
        data_preparation._apply_preprocessing_steps_to_data_and_metadata(
            data=table,
            metadata=metadata,
            preprocessing=preprocessing,
            agg_client=None,
        )
    )

    assert pd.api.types.is_integer_dtype(data["flag"].dtype)
    assert str(data["flag"].dtype) == "Int32"
    assert pd.isna(data["flag"].iloc[2])
    assert data["risk_group"].dtype == "Int64"
    assert data["risk_group"].tolist() == [2, 1, 2, 1]
    assert transformed_metadata["risk_group"]["enumerations"] == {
        1: "high",
        2: "other",
    }
