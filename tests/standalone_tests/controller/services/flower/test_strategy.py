import asyncio
import shutil
import subprocess
from types import SimpleNamespace
from unittest.mock import AsyncMock
from unittest.mock import Mock
from uuid import UUID

import httpx
import pytest

from exaflow import exareme3_preprocessing_step_classes
from exaflow.algorithms.specifications import AlgorithmSpecification
from exaflow.algorithms.specifications import PreprocessingStepName
from exaflow.algorithms.utils.inputdata_utils import Inputdata
from exaflow.controller.services import specifications as catalog
from exaflow.controller.services.api.algorithm_spec_dtos import (
    _convert_algorithm_specification_to_dto,
)
from exaflow.controller.services.api.analysis_request_dtos import AnalysisRequestDTO
from exaflow.controller.services.api.analysis_request_validator import (
    validate_analysis_request,
)
from exaflow.controller.services.errors import FlowerUnavailableError
from exaflow.controller.services.errors import WorkerTaskTimeoutError
from exaflow.controller.services.flower import client
from exaflow.controller.services.flower.strategy import FlowerStrategy
from exaflow.controller.worker_client.app import WorkerClientTimeoutException
from exaflow.protos.worker import worker_pb2
from exaflow.worker_communication import AnalysisExecutionError
from exaflow.worker_communication import BadUserInput
from exaflow.worker_communication import CommonDataElement
from exaflow.worker_communication import InsufficientDataError


@pytest.fixture
def dto():
    return AnalysisRequestDTO.model_validate(
        {
            "inputdata": {
                "data_model": "m:1",
                "datasets": ["a"],
                "validation_datasets": ["b"],
                "variables": ["x", "y"],
            },
            "algorithm": {
                "name": "xgboost",
                "x": ["x"],
                "y": ["y"],
                "parameters": {"positive_class": 1},
            },
        }
    )


def test_catalog_gate_and_preprocessing(monkeypatch, dto):
    monkeypatch.setattr(catalog, "flower", SimpleNamespace(enabled=False))
    assert "xgboost" not in catalog.Specifications().enabled_algorithms
    monkeypatch.setattr(catalog, "flower", SimpleNamespace(enabled=True))
    specs = catalog.Specifications()
    assert specs.get_algorithm_type("xgboost") == catalog.AlgorithmType.FLOWER
    assert specs.get_component_types("xgboost") == []
    spec = specs.enabled_algorithms["xgboost"]
    assert spec.requires_validation_datasets
    assert set(spec.unsupported_preprocessing) == (
        set(exareme3_preprocessing_step_classes)
        - {PreprocessingStepName.MISSING_VALUES_HANDLER}
    )
    assert (
        _convert_algorithm_specification_to_dto(spec).unsupported_preprocessing
        == spec.unsupported_preprocessing
    )
    with pytest.raises(ValueError, match="cannot be unsupported"):
        AlgorithmSpecification.model_validate(
            {**spec.model_dump(), "required_preprocessing": ["standard_scaler"]}
        )


def test_preprocessing_restrictions(monkeypatch, dto, cdes):
    data = dto.model_dump()
    data["preprocessing"] = [
        {
            "name": "missing_values_handler",
            "variables": ["x", "y"],
            "parameters": {"strategies": {"x": "mean", "y": "drop"}},
        }
    ]
    validate_xgboost(monkeypatch, AnalysisRequestDTO.model_validate(data), cdes)
    data["preprocessing"].append(
        {"name": "standard_scaler", "variables": ["x"], "parameters": {}}
    )
    with pytest.raises(
        BadUserInput, match="does not support preprocessing step 'standard_scaler'"
    ):
        validate_xgboost(monkeypatch, AnalysisRequestDTO.model_validate(data), cdes)


@pytest.fixture
def cdes():
    return {
        "x": CommonDataElement(code="x", label="X", type="continuous", min=0, max=120),
        "y": CommonDataElement(
            code="y",
            label="Y",
            type="binary",
            enumerations={0: "No", 1: "Yes"},
        ),
    }


def validate_xgboost(monkeypatch, dto, cdes):
    monkeypatch.setattr(catalog, "flower", SimpleNamespace(enabled=True))
    specs = catalog.Specifications()
    landscape = Mock()
    landscape.get_all_available_datasets_per_data_model.return_value = {
        "m:1": ["a", "b"]
    }
    landscape.get_cdes.return_value = {
        **cdes,
        "dataset": CommonDataElement(
            code="dataset",
            label="Dataset",
            type="nominal",
            enumerations={1: "a", 2: "b"},
        ),
    }
    validate_analysis_request(
        dto, specs.enabled_algorithms, specs.enabled_preprocessing_steps, landscape
    )


def test_shared_validator_rejects_overlapping_datasets(monkeypatch, dto, cdes):
    dto.inputdata.validation_datasets.append("a")
    with pytest.raises(BadUserInput, match="Training and validation datasets overlap"):
        validate_xgboost(monkeypatch, dto, cdes)


@pytest.mark.parametrize("rate", [0.00001, 0.1, 1, None])
def test_shared_learning_rate_bounds(monkeypatch, dto, cdes, rate):
    dto.algorithm.parameters.update(positive_class=0, learning_rate=rate)
    validate_xgboost(monkeypatch, dto, cdes)


@pytest.mark.parametrize(
    "parameters",
    [
        {"learning_rate": -0.1},
        {"learning_rate": 0},
        {"learning_rate": 0.0000099},
        {"learning_rate": 1.01},
        {"positive_class": 2},
        {"positive_class": "1"},
        {"positive_class": False},
        {"num_rounds": 0.5},
        {"unknown": 1},
    ],
)
def test_shared_parameter_validation(monkeypatch, dto, cdes, parameters):
    dto.algorithm.parameters.update(parameters)
    with pytest.raises(BadUserInput):
        validate_xgboost(monkeypatch, dto, cdes)


@pytest.mark.parametrize("kind", ["nominal", "ordinal"])
def test_shared_validator_requires_binary_outcome(monkeypatch, dto, cdes, kind):
    cdes["y"] = CommonDataElement(
        code="y", label="Y", type=kind, enumerations={0: "No", 1: "Yes"}
    )
    with pytest.raises(BadUserInput):
        validate_xgboost(monkeypatch, dto, cdes)


def make_strategy(dto, cdes, locations, *, needs_aggregation=False):
    controller = Mock(task_timeout=30)
    handlers = [
        SimpleNamespace(
            worker_id=worker,
            prepare_flower=AsyncMock(
                return_value=worker_pb2.PrepareFlowerResponse(
                    worker_id=worker, roles=roles
                )
            ),
        )
        for worker, roles in locations.items()
    ]
    controller.get_worker_tasks_handlers.return_value = handlers
    landscape = controller.worker_landscape_aggregator
    landscape.get_worker_specific_datasets.side_effect = lambda w, model, labels: [
        label
        for label in labels
        if {"a": "training", "b": "validation"}[label] in locations[w]
    ]
    landscape.get_dataset_codes.side_effect = lambda model, labels: [
        {"a": 13, "b": 14}[label] for label in labels
    ]
    prepared = SimpleNamespace(
        source_inputdata=Inputdata(
            data_model="m:1",
            variables=["x", "y"],
            datasets=[13],
            validation_datasets=[14],
        ),
        source_cdes=cdes,
        transformed_cdes={**cdes, "unused": Mock()},
    )
    strategy = FlowerStrategy(
        controller, dto, prepared=prepared, needs_aggregation=needs_aggregation
    )
    controller.get_worker_tasks_handlers.assert_called_once_with(
        "m:1", ["a", "b"], dto.request_id
    )
    return strategy, handlers


@pytest.mark.parametrize(
    "status, error", [(422, BadUserInput), (408, AnalysisExecutionError)]
)
def test_execution_rejection(dto, cdes, monkeypatch, status, error):
    strategy, handlers = make_strategy(dto, cdes, {"w": ["training", "validation"]})
    http = AsyncMock()
    http.post.return_value = httpx.Response(status)
    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        Mock(return_value=AsyncMock(__aenter__=AsyncMock(return_value=http))),
    )
    with pytest.raises(error):
        asyncio.run(strategy.execute())
    http.post.assert_awaited_once()
    assert http.post.await_args.args == (f"/executions/{strategy._context_id}",)
    payload = http.post.await_args.kwargs["json"]
    request_id, preparation, timeout = handlers[0].prepare_flower.await_args.args
    assert request_id == strategy._request_id
    assert str(preparation.context_id) == strategy._context_id
    assert timeout == 30
    assert preparation.algorithm == payload["algorithm"]
    assert preparation.model_dump(mode="json")["metadata"] == payload["metadata"]
    assert preparation.datasets_by_role == {"training": [13], "validation": [14]}
    assert payload == {
        "request_id": strategy._request_id,
        "algorithm": dto.algorithm.model_dump(mode="json"),
        "metadata": {
            "x": cdes["x"].model_dump(),
            "y": {
                **cdes["y"].model_dump(),
                "enumerations": [
                    {"code": 0, "label": "No"},
                    {"code": 1, "label": "Yes"},
                ],
            },
        },
        "participants": {"w": ["training", "validation"]},
        "deadline": preparation.expires_at.isoformat(),
    }


def test_worker_specific_inputs_and_single_submission(dto, cdes, monkeypatch):
    step = Mock()
    step.model_dump.return_value = {"name": "missing_values_handler"}
    dto = dto.model_copy(update={"preprocessing": [step]})
    roles = {"w1": ["training"], "w2": ["validation"]}
    strategy, handlers = make_strategy(dto, cdes, roles)
    submit = AsyncMock(return_value={"result": 1})
    monkeypatch.setattr(client, "execute", submit)
    asyncio.run(strategy.execute())
    training, validation = [h.prepare_flower.await_args.args[1] for h in handlers]
    step.model_dump.assert_called_once_with()
    assert training.preprocessing == validation.preprocessing
    assert training.preprocessing == [step.model_dump.return_value]
    assert training.datasets_by_role == {"training": [13]}
    assert validation.datasets_by_role == {"validation": [14]}
    submit.assert_awaited_once()
    assert submit.await_args.args[1]["participants"] == roles


@pytest.mark.parametrize(
    "failure, error",
    [
        (
            worker_pb2.PrepareFlowerResponse(worker_id="w", roles=["training"]),
            AnalysisExecutionError,
        ),
        (
            worker_pb2.PrepareFlowerResponse(
                worker_id="other", roles=["training", "validation"]
            ),
            AnalysisExecutionError,
        ),
        (WorkerClientTimeoutException("timeout", "w"), WorkerTaskTimeoutError),
    ],
)
def test_rejected_preparation_never_starts_run(dto, cdes, monkeypatch, failure, error):
    strategy, handlers = make_strategy(dto, cdes, {"w": ["training", "validation"]})
    submit = AsyncMock()
    monkeypatch.setattr(client, "execute", submit)
    handlers[0].prepare_flower.side_effect = [failure]
    with pytest.raises(error):
        asyncio.run(strategy.execute())
    submit.assert_not_awaited()


def test_incomplete_coverage_stops_before_preparation(dto, cdes):
    strategy, handlers = make_strategy(dto, cdes, {"w": ["training"]})
    with pytest.raises(BadUserInput, match="coverage"):
        asyncio.run(strategy.execute())
    handlers[0].prepare_flower.assert_not_awaited()


def test_missing_dataset_during_code_lookup_stops_preparation(dto, cdes):
    strategy, handlers = make_strategy(dto, cdes, {"w": ["training", "validation"]})
    landscape = strategy._controller.worker_landscape_aggregator
    landscape.get_dataset_codes.side_effect = KeyError("a")
    with pytest.raises(BadUserInput, match="locations changed"):
        asyncio.run(strategy.execute())
    handlers[0].prepare_flower.assert_not_awaited()


def test_insufficient_data_cancels_parallel_preparations(dto, cdes, monkeypatch):
    strategy, handlers = make_strategy(
        dto, cdes, {"w1": ["training"], "w2": ["validation"]}
    )
    submit = AsyncMock()
    monkeypatch.setattr(client, "execute", submit)
    started = asyncio.Event()
    cancelled = asyncio.Event()

    async def insufficient(*args):
        await started.wait()
        raise InsufficientDataError("Too few rows")

    async def blocked(*args):
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            cancelled.set()

    handlers[0].prepare_flower.side_effect = insufficient
    handlers[1].prepare_flower.side_effect = blocked
    with pytest.raises(InsufficientDataError):
        asyncio.run(asyncio.wait_for(strategy.execute(), timeout=2))
    assert cancelled.is_set()
    submit.assert_not_awaited()


def test_aggregation_closes_before_flower_submission(dto, cdes, monkeypatch):
    context = AsyncMock()
    configure = Mock(return_value=context)
    monkeypatch.setattr(
        "exaflow.controller.services.strategy_interface.aggregation_context", configure
    )
    strategy, _ = make_strategy(
        dto, cdes, {"w": ["training", "validation"]}, needs_aggregation=True
    )

    async def submit(*args):
        context.__aexit__.assert_awaited_once()
        return {}

    monkeypatch.setattr(client, "execute", submit)
    asyncio.run(strategy.execute())
    assert configure.call_args.kwargs["num_workers"] == 1


def test_retry_only_transient_status_reads(monkeypatch):
    monkeypatch.setattr(asyncio, "sleep", AsyncMock())
    request = httpx.Request("GET", "http://test")
    http = AsyncMock()
    http.get.side_effect = [
        httpx.ReadTimeout("test"),
        httpx.Response(503),
        httpx.Response(200, request=request, json={"state": "failed"}),
    ]
    assert asyncio.run(client._read(http, "/")).state == "failed"
    assert http.get.await_count == 3
    http.post.return_value = httpx.Response(503, request=request)
    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        Mock(return_value=AsyncMock(__aenter__=AsyncMock(return_value=http))),
    )
    with pytest.raises(FlowerUnavailableError):
        asyncio.run(client.execute("id", {}, 10))
    http.post.assert_awaited_once_with("/executions/id", json={})


@pytest.mark.parametrize(
    "error",
    [httpx.ReadTimeout, httpx.ReadError, httpx.WriteError, httpx.RemoteProtocolError],
)
def test_lost_start_response_cancels_with_the_original_attempt(monkeypatch, error):
    seen = []

    def handle(request):
        seen.append(
            (
                request.url.path,
                request.headers["controller-id"],
                UUID(request.headers["flower-attempt"]),
            )
        )
        if not request.url.path.endswith("/cancel"):
            raise error("Lost response")
        return httpx.Response(200)

    async_client = httpx.AsyncClient
    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        lambda **kwargs: async_client(transport=httpx.MockTransport(handle), **kwargs),
    )
    for _ in range(2):
        with pytest.raises(FlowerUnavailableError):
            asyncio.run(client.execute("id", {}, 10))
    assert seen[0][2] != seen[2][2]
    assert seen == [
        (path, client.CONTROLLER_ID, attempt)
        for attempt in (seen[0][2], seen[2][2])
        for path in ("/executions/id", "/executions/id/cancel")
    ]


def test_timeout_requests_cancel(monkeypatch):
    http = AsyncMock()
    http.post.return_value = httpx.Response(
        200,
        request=httpx.Request("POST", "http://test"),
        json={"state": "running"},
    )
    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        Mock(return_value=AsyncMock(__aenter__=AsyncMock(return_value=http))),
    )
    with pytest.raises(AnalysisExecutionError, match="timed out"):
        asyncio.run(client.execute("id", {}, 0.01))
    http.post.assert_awaited_with("/executions/id/cancel", timeout=5)


@pytest.mark.skipif(shutil.which("helm") is None, reason="helm is not installed")
@pytest.mark.parametrize("enabled", [False, True])
def test_worker_mounts_and_controller_gate(enabled):
    rendered = subprocess.check_output(
        [
            "helm",
            "template",
            "test",
            "kubernetes",
            "--set",
            f"flower.enabled={str(enabled).lower()}",
            "--set-string",
            r"flower.algorithm_folders=/opt/first\,/opt/second",
            "--show-only",
            "templates/exaflow-localworker.yaml",
            "--show-only",
            "templates/exaflow-controller.yaml",
        ],
        text=True,
    )
    assert ("name: supernode" in rendered) == enabled
    assert rendered.count("mountPath: /opt/flower-data") == (2 if enabled else 0)
    assert ("name: FLOWER_COORDINATOR_URL" in rendered) == enabled
    assert rendered.count("name: FLOWER_ALGORITHM_FOLDERS") == int(enabled)
    assert ('value: "/opt/first,/opt/second"' in rendered) == enabled
    if enabled:
        sidecar = rendered.split("name: supernode", 1)[1]
        assert "mountPath: /opt/csvs" not in sidecar
        assert "mountPath: /opt/data" not in sidecar


def test_exhausted_status_reads_cancel_without_resubmission(monkeypatch):
    monkeypatch.setattr(asyncio, "sleep", AsyncMock())
    http = AsyncMock()
    http.post.return_value = httpx.Response(
        200,
        request=httpx.Request("POST", "http://test"),
        json={"state": "running"},
    )
    http.get.side_effect = httpx.ReadTimeout("test")
    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        Mock(return_value=AsyncMock(__aenter__=AsyncMock(return_value=http))),
    )
    with pytest.raises(FlowerUnavailableError):
        asyncio.run(client.execute("id", {}, 10))
    assert http.get.await_count == 3
    assert [call.args[0] for call in http.post.await_args_list] == [
        "/executions/id",
        "/executions/id/cancel",
    ]


def test_capacity_failure_does_not_retry_or_cancel(monkeypatch):
    http = AsyncMock()
    http.post.return_value = httpx.Response(429)
    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        Mock(return_value=AsyncMock(__aenter__=AsyncMock(return_value=http))),
    )
    with pytest.raises(client.FlowerCapacityError):
        asyncio.run(client.execute("id", {}, 10))
    http.post.assert_awaited_once()
    http.get.assert_not_awaited()


@pytest.mark.parametrize("code", [404, 409, 410])
def test_execution_loss_is_terminal(code):
    http = AsyncMock()
    http.get.return_value = httpx.Response(code)
    with pytest.raises(client.FlowerExecutionLostError):
        asyncio.run(client._read(http, "/"))
    http.get.assert_awaited_once()
