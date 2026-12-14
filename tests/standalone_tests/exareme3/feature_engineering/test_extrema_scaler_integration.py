"""Worker preprocessing chains and error propagation/cleanup for extrema scalers."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from exaflow.algorithms.utils.inputdata_utils import Inputdata
from exaflow.worker.exareme3.udf import udf_service
from exaflow.worker_communication import AnalysisExecutionError
from exaflow.worker_communication import BadUserInput
from exaflow.worker_communication import InsufficientDataError
from tests.standalone_tests.fedloom.utils.dummy_agg_client import DummyAggClient


def test_ordered_preprocessing_chain_uses_derived_source():
    frame = pd.DataFrame({"x": np.linspace(-4, 8, 40)})
    source = frame["x"].copy()
    result, metadata = udf_service._apply_preprocessing_steps_to_data_and_metadata(
        data=frame,
        metadata={
            "x": {
                "code": "x",
                "label": "x",
                "sql_type": "real",
                "is_categorical": False,
            }
        },
        preprocessing=[
            {
                "name": "missing_values_handler",
                "variables": ["x"],
                "parameters": {"strategies": {"x": "drop"}},
            },
            {
                "name": "minmax_scaler",
                "variables": ["x"],
                "parameters": {
                    "new_column_names": ["range_scaled"],
                    "feature_range": [-2, 2],
                },
            },
            {
                "name": "maxabs_scaler",
                "variables": ["range_scaled"],
                "parameters": {
                    "new_column_names": ["final_scaled"],
                },
            },
        ],
        agg_client=DummyAggClient(),
    )
    pd.testing.assert_series_equal(result["x"], source)
    np.testing.assert_allclose(result["range_scaled"], np.linspace(-2, 2, 40))
    np.testing.assert_allclose(result["final_scaled"], np.linspace(-1, 1, 40))
    assert list(result) == ["x", "range_scaled", "final_scaled"]
    assert metadata["final_scaled"]["sql_type"] == "real"


@pytest.mark.parametrize("name", ["minmax_scaler", "maxabs_scaler"])
def test_worker_checks_scaler_rows_before_fitting(monkeypatch, name):
    monkeypatch.setattr(udf_service.worker_config.privacy, "minimum_row_count", 3)
    with pytest.raises(InsufficientDataError, match="minimum required is 3"):
        udf_service._apply_preprocessing_steps_to_data_and_metadata(
            data=pd.DataFrame({"x": [1.0, 2.0]}),
            metadata={},
            preprocessing=[
                {
                    "name": name,
                    "variables": ["x"],
                    "parameters": {
                        "new_column_names": ["scaled"],
                    },
                }
            ],
            agg_client=None,
        )


@pytest.mark.parametrize(
    "name,options,values,error,message",
    [
        (
            "minmax_scaler",
            {"feature_range": [-1e308, 1e308]},
            [0.0, 1.0] * 20,
            AnalysisExecutionError,
            "finite scaling parameters",
        ),
        ("minmax_scaler", {}, [0.0, np.inf] * 20, BadUserInput, "infinite"),
        ("maxabs_scaler", {}, [0.0, np.inf] * 20, BadUserInput, "infinite"),
        (
            "minmax_scaler",
            {},
            [0.0, np.nan] * 20,
            AnalysisExecutionError,
            "missing values",
        ),
        (
            "maxabs_scaler",
            {},
            [0.0, np.nan] * 20,
            AnalysisExecutionError,
            "missing values",
        ),
    ],
)
def test_worker_translates_errors_cleans_up_and_accepts_next_request(
    monkeypatch, name, options, values, error, message
):
    class Client(DummyAggClient):
        unregistered = False
        closed = False

        def unregister(self):
            self.unregistered = True

        def close(self):
            self.closed = True

    frame = pd.DataFrame({"x": values})
    client = Client()
    monkeypatch.setattr(
        udf_service, "_get_udf_or_raise", lambda _: lambda data: {"rows": len(data)}
    )
    monkeypatch.setattr(
        udf_service, "_wrap_udf_with_lazy_aggregation_if_enabled", lambda _, udf: udf
    )
    monkeypatch.setattr(
        udf_service, "_load_worker_data_for_udf", lambda **_: frame.copy()
    )
    monkeypatch.setattr(
        udf_service, "_create_aggregation_client_if_required", lambda **_: client
    )
    monkeypatch.setattr(
        udf_service.exareme3_registry, "min_rows_check_required", lambda _: False
    )
    monkeypatch.setattr(
        udf_service.exareme3_registry, "aggregation_server_required", lambda _: False
    )

    def run(parameters):
        return udf_service.run_udf(
            request_id="extrema-test",
            udf_registry_key="extrema-test",
            kw_args={},
            system_args=SimpleNamespace(
                context_id="extrema-test",
                preprocessing=[
                    {"name": name, "variables": ["x"], "parameters": parameters}
                ],
                metadata={
                    "x": {
                        "code": "x",
                        "label": "x",
                        "sql_type": "real",
                        "is_categorical": False,
                    }
                },
                inputdata=Inputdata(
                    data_model="test:0.1", datasets=["test"], variables=["x"]
                ),
                add_dataset_variable=False,
            ),
        )

    params = {"new_column_names": ["scaled"]}
    with pytest.raises(error, match=message):
        run({**params, **options})
    assert client.unregistered and client.closed
    frame = pd.DataFrame({"x": np.arange(40.0)})
    client = Client()
    result = run(params)
    assert result == {"rows": 40}
    assert client.closed
    assert not client.unregistered
