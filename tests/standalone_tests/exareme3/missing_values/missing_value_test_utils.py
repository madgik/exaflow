"""Fixtures for the source-preserving missing-value step contracts."""

from types import SimpleNamespace

from exaflow import exareme3_preprocessing_step_classes
from exaflow.algorithms.utils.inputdata_utils import Inputdata
from exaflow.controller.services.api.analysis_request_dtos import AnalysisRequestDTO
from exaflow.controller.services.api.analysis_request_validator import (
    _validate_and_apply_preprocessing,
)
from exaflow.worker.exareme3.udf import udf_service
from exaflow.worker_communication import CommonDataElement
from tests.standalone_tests.fedloom.utils.dummy_agg_client import DummyAggClient


def metadata():
    return {
        "x": {"code": "x", "label": "X", "sql_type": "int", "is_categorical": False},
        "y": {"code": "y", "label": "Y", "sql_type": "real", "is_categorical": False},
        "c": {
            "code": "c",
            "label": "Category",
            "sql_type": "text",
            "is_categorical": True,
            "enumerations": {"B": "Beta", "A": "Alpha"},
        },
        "ci": {
            "code": "ci",
            "label": "Coded",
            "sql_type": "int",
            "is_categorical": True,
            "enumerations": {"0": "No", "1": "Yes"},
        },
    }


def validate(name, parameters, meta=None):
    meta = metadata() if meta is None else meta
    request = AnalysisRequestDTO(
        inputdata={
            "data_model": "test:0.1",
            "datasets": ["test"],
            "variables": list(meta),
        },
        preprocessing=[{"name": name, "parameters": parameters}],
        algorithm={"name": "describe", "x": [], "y": ["x"], "parameters": {}},
    )
    return _validate_and_apply_preprocessing(
        request,
        {name: exareme3_preprocessing_step_classes[name].get_specification()},
        {k: CommonDataElement(**v) for k, v in meta.items()},
    )


class Client(DummyAggClient):
    closed = False
    unregistered = False

    def close(self):
        self.closed = True

    def unregister(self):
        self.unregistered = True

    def union(self, value):
        raise AssertionError("Observed category unions are forbidden")


def run_worker(monkeypatch, name, params, frame, client, check_min_rows=False):
    monkeypatch.setattr(
        udf_service,
        "_get_udf_or_raise",
        lambda _: lambda data: {"rows": len(data), "columns": list(data.columns)},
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
        lambda _: check_min_rows,
    )
    monkeypatch.setattr(
        udf_service.exareme3_registry, "aggregation_server_required", lambda _: False
    )
    return udf_service.run_udf(
        request_id="missing-test",
        udf_registry_key="missing-test",
        kw_args={},
        system_args=SimpleNamespace(
            context_id="missing-test",
            metadata=metadata(),
            preprocessing=[{"name": name, "parameters": params}],
            inputdata=Inputdata(
                data_model="test:0.1",
                datasets=["test"],
                variables=params["source_variables"],
            ),
            add_dataset_variable=False,
        ),
    )
