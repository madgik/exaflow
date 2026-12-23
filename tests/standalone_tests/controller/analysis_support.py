"""Helpers for controller event-loop and liveness tests."""

import asyncio
import logging
import sys
import threading
import time
import types

from pydantic import BaseModel

from exaflow.algorithms.utils.inputdata_utils import Inputdata
from exaflow.controller.http.app import app
from exaflow.controller.services.api.analysis_request_dtos import AnalysisAlgorithmDTO
from exaflow.controller.services.api.analysis_request_dtos import AnalysisInputDataDTO
from exaflow.controller.services.api.analysis_request_dtos import AnalysisRequestDTO
from exaflow.controller.services.api.analysis_request_validator import PreparedAnalysis
from exaflow.controller.services.exareme3.strategies import Exareme3Strategy
from tests.standalone_tests.controller.asgi_client import controller_client

ANALYSIS_BODY = {
    "inputdata": {
        "data_model": "dementia:0.1",
        "datasets": ["ppmi0"],
        "variables": ["x"],
    },
    "algorithm": {"name": "sample_algo", "y": ["x"]},
}

VALID_REQUEST_IDS = ("a", "X" * 128, "Analysis_123-abC")
INVALID_REQUEST_IDS = (
    "",
    "a" * 129,
    "request id",
    "request.id",
    "request:id",
    "requést",
    "request\tid",
    "request\rid",
    "request\nid",
    "request\n",
    "request\x00id",
    "request\u2028id",
)


class ResultModel(BaseModel):
    thread_name: str


def set_max_concurrent_experiments(limit: int) -> None:
    """Point the controller at a limit and drop any executor cached so far."""
    from exaflow.controller import config as ctrl_config

    ctrl_config.max_concurrent_experiments = limit
    module = sys.modules.get("exaflow.controller.services.analysis_execution")
    reset = getattr(module, "reset_analysis_execution", None) if module else None
    if reset is not None:
        reset()


def analysis_request() -> AnalysisRequestDTO:
    return AnalysisRequestDTO(
        inputdata=AnalysisInputDataDTO(
            data_model="dementia:0.1",
            datasets=["ppmi0"],
            variables=["x"],
        ),
        algorithm=AnalysisAlgorithmDTO(name="sample_algo", y=["x"]),
    )


def build_strategy(*, needs_aggregation=False, algorithm_name="sample_algo"):
    strategy = object.__new__(Exareme3Strategy)
    strategy._needs_aggregation = needs_aggregation
    strategy._analysis_request_dto = analysis_request()
    strategy._algorithm_name = algorithm_name
    strategy._request_id = "req"
    strategy._context_id = "ctx"
    strategy._logger = logging.getLogger("test")
    strategy._worker_tasks_handlers = []
    strategy._controller = types.SimpleNamespace(
        task_timeout=300,
        worker_landscape_aggregator=types.SimpleNamespace(
            get_metadata=lambda data_model, variable_names: {},
            get_dataset_codes=lambda data_model, labels: (
                None
                if not labels
                else [int(label.removeprefix("ppmi")) for label in labels]
            ),
        ),
    )
    dto_inputdata = strategy._analysis_request_dto.inputdata
    wla = strategy._controller.worker_landscape_aggregator
    source = Inputdata(
        data_model=dto_inputdata.data_model,
        datasets=wla.get_dataset_codes(
            dto_inputdata.data_model, dto_inputdata.datasets
        ),
        validation_datasets=wla.get_dataset_codes(
            dto_inputdata.data_model, dto_inputdata.validation_datasets
        ),
        filters=dto_inputdata.filters,
        variables=dto_inputdata.variables,
    )
    strategy._prepared = PreparedAnalysis(source, {}, source, {})
    return strategy


def patch_algorithm(monkeypatch, strategies_module, algorithm_cls, name="sample_algo"):
    monkeypatch.setattr(
        strategies_module, "exareme3_algorithm_classes", {name: algorithm_cls}
    )
    monkeypatch.setattr(
        strategies_module, "log_experiment_execution", lambda *args, **kwargs: None
    )


def run_coroutine_in_thread(coroutine_fn, result):
    def runner():
        try:
            asyncio.run(coroutine_fn())
            result["done"] = True
        except BaseException as exc:  # noqa: BLE001
            result["error"] = exc

    thread = threading.Thread(target=runner, daemon=True)
    thread.start()
    return thread


def assert_livez_while_blocked(started, release, drive):
    """GET /livez must succeed while drive() is inside its blocking section."""
    result = {}

    async def scenario():
        async with controller_client(app) as client:

            async def poll():
                await asyncio.to_thread(started.wait, 5)
                response = await client.get("/livez")
                result["livez"] = response.status_code

            poll_task = asyncio.create_task(poll())
            response = await drive(client)
            result["analysis"] = response.status_code
            await poll_task

    thread = run_coroutine_in_thread(scenario, result)
    assert started.wait(timeout=3), "blocking section was not entered"
    time.sleep(0.5)
    livez_while_blocked = result.get("livez")
    release.set()
    thread.join(timeout=5)
    assert livez_while_blocked == 200, {
        "livez_while_blocked": livez_while_blocked,
        "after_release": dict(result),
    }
    if result.get("error") is not None:
        raise result["error"]
    assert result.get("done"), result
    assert result.get("analysis") == 200, result
    assert not thread.is_alive()
