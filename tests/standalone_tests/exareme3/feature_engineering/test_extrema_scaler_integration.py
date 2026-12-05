"""Cross-scaler composition and actual worker error propagation/cleanup."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from exaflow.algorithms.fedloom import MaxAbsScaler
from exaflow.algorithms.fedloom import MinMaxScaler
from exaflow.algorithms.fedloom.compose import ColumnTransformer
from exaflow.algorithms.fedloom.pipeline import Pipeline
from exaflow.algorithms.utils.inputdata_utils import Inputdata
from exaflow.worker.exareme3.udf import udf_service
from exaflow.worker_communication import AnalysisExecutionError
from exaflow.worker_communication import BadUserInput
from tests.standalone_tests.fedloom.utils.dummy_agg_client import DummyAggClient


@pytest.mark.parametrize(
    "scaler_type,expected",
    [(MinMaxScaler, [[0], [0.5], [1]]), (MaxAbsScaler, [[-1], [0], [1]])],
)
def test_native_pipeline_and_column_transformer_accept_scalers(scaler_type, expected):
    frame = pd.DataFrame({"x": [-2.0, 0.0, 2.0], "keep": [3.0, 4.0, 5.0]})
    pipeline = Pipeline([("scale", scaler_type())])
    pipeline.fit(
        agg_client=DummyAggClient(),
        data=frame,
        categorical_vars=[],
        numerical_vars=["x"],
    )
    np.testing.assert_allclose(
        pipeline.transform(frame, categorical_vars=[], numerical_vars=["x"]), expected
    )
    columns = ColumnTransformer(
        [("scale", scaler_type(), ["x"])], remainder="passthrough"
    )
    columns.fit(
        agg_client=DummyAggClient(),
        data=frame,
        categorical_vars=[],
        numerical_vars=["x", "keep"],
    )
    np.testing.assert_allclose(
        columns.transform(frame, categorical_vars=[], numerical_vars=["x", "keep"]),
        np.column_stack([expected, frame["keep"]]),
    )


def test_ordered_preprocessing_chain_uses_derived_source_without_pipeline_changes():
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
                "name": "minmax_scaler",
                "parameters": {
                    "source_variables": ["x"],
                    "new_column_names": ["range_scaled"],
                    "feature_range": [-2, 2],
                },
            },
            {
                "name": "maxabs_scaler",
                "parameters": {
                    "source_variables": ["range_scaled"],
                    "new_column_names": ["final_scaled"],
                },
            },
        ],
        check_min_rows=False,
        agg_client=DummyAggClient(),
    )
    pd.testing.assert_series_equal(result["x"], source)
    np.testing.assert_allclose(result["range_scaled"], np.linspace(-2, 2, 40))
    np.testing.assert_allclose(result["final_scaled"], np.linspace(-1, 1, 40))
    assert list(result) == ["x", "range_scaled", "final_scaled"]
    assert metadata["final_scaled"]["sql_type"] == "real"


@pytest.mark.parametrize(
    "name,options,values,error",
    [
        (
            "minmax_scaler",
            {"feature_range": [-1e308, 1e308]},
            [0.0, 1.0] * 20,
            AnalysisExecutionError,
        ),
        ("minmax_scaler", {}, [0.0, np.inf] * 20, BadUserInput),
        ("maxabs_scaler", {}, [0.0, np.inf] * 20, BadUserInput),
    ],
)
def test_worker_translates_errors_cleans_up_and_accepts_next_request(
    monkeypatch, name, options, values, error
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
                preprocessing=[{"name": name, "parameters": parameters}],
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

    params = {"source_variables": ["x"], "new_column_names": ["scaled"]}
    with pytest.raises(error):
        run({**params, **options})
    assert client.unregistered and client.closed
    frame = pd.DataFrame({"x": np.arange(40.0)})
    client = Client()
    result = run(params)
    assert result == {"rows": 40}
    assert client.closed
    assert not client.unregistered
