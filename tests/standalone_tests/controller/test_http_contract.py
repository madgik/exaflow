"""Pin the HTTP contract of the controller routes.

The expectations below (status codes, ``Content-Type`` headers and bodies) were
captured from a live run of ``exaflow.controller.http.app.app`` through
``controller_client(app)`` and are asserted here so that any drift in the served
response is caught. No source under ``exaflow/`` is exercised beyond driving the
real routes; the service layer is stubbed via ``monkeypatch`` exactly as in
``test_threaded_endpoint_errors.py``.
"""

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest

from exaflow.algorithms.exareme3.utils.error_translation import translate_fedloom_error
from exaflow.algorithms.fedloom.exceptions import FedErrorReason
from exaflow.algorithms.fedloom.exceptions import FedStateError
from exaflow.algorithms.fedloom.exceptions import FedValueError
from exaflow.controller.http import endpoints
from exaflow.controller.http import request_body_limit
from exaflow.controller.http.app import app
from exaflow.controller.services import analysis_service
from exaflow.controller.services.analysis_execution import AnalysisCapacityExceeded
from exaflow.controller.services.api.algorithm_spec_dtos import (
    algorithm_specifications_dtos,
)
from exaflow.controller.services.api.algorithm_spec_dtos import (
    preprocessing_step_specifications_dtos,
)
from exaflow.controller.services.api.analysis_request_validator import BadRequest
from exaflow.controller.services.api.inputdata_spec_dtos import (
    inputdata_specification_dto,
)
from exaflow.controller.services.errors import ControllerShuttingDownError
from exaflow.controller.services.errors import WorkerTaskTimeoutError
from exaflow.controller.services.errors import WorkerUnresponsiveError
from exaflow.controller.worker_client.app import WorkerMessageTooLargeError
from exaflow.data_filters import FilterError
from exaflow.worker_communication import BadUserInput
from exaflow.worker_communication import DataModelAttributes
from exaflow.worker_communication import DataModelUnavailable
from exaflow.worker_communication import DatasetUnavailable
from exaflow.worker_communication import InsufficientDataError
from tests.standalone_tests.controller.analysis_support import INVALID_REQUEST_IDS
from tests.standalone_tests.controller.analysis_support import VALID_REQUEST_IDS
from tests.standalone_tests.controller.asgi_client import controller_client

TEXT_CONTENT_TYPE = "text/plain; charset=utf-8"
JSON_CONTENT_TYPE = "application/json"

INSUFFICIENT_DATA_MESSAGE = (
    "The algorithm could not run with the input "
    "provided because there are insufficient data."
)

ANALYSIS_SUCCESS_BODY = '{"result": 1}'

ANALYSIS_REQUEST = {
    "inputdata": {
        "data_model": "data_model",
        "datasets": ["dataset"],
        "variables": ["variable"],
    },
    "algorithm": {"name": "algorithm", "y": ["variable"]},
}


class FakeWorkerLandscapeAggregator:
    """A configurable stand-in for ``WorkerLandscapeAggregator``."""

    def __init__(
        self,
        *,
        datasets=None,
        locations=None,
        variables=None,
        cdes=None,
        attributes=None,
    ):
        self._datasets = datasets or {}
        self._locations = locations or {}
        self._variables = variables or {}
        self._cdes = cdes or {}
        self._attributes = attributes or {}

    def get_all_available_datasets_per_data_model(self):
        return self._datasets

    def get_datasets_locations(self):
        return SimpleNamespace(datasets_locations=self._locations)

    def get_datasets_variables(self):
        return SimpleNamespace(datasets_variables=self._variables)

    def get_cdes_per_data_model(self):
        return self._cdes

    def get_data_models_attributes(self):
        return self._attributes

    async def update_async(self):
        return None

    def healthcheck(self):
        return None


def _raising_worker_landscape_aggregator(error):
    class _Aggregator:
        def get_all_available_datasets_per_data_model(self):
            raise error

    return _Aggregator()


class _FakeStrategy:
    async def execute(self):
        return ANALYSIS_SUCCESS_BODY


async def _get(path):
    async with controller_client(app) as client:
        response = await client.get(path)
        return (
            response.status_code,
            response.headers.get("content-type"),
            response.text,
        )


async def _post(path, json_body=None):
    async with controller_client(app) as client:
        response = await client.post(path, json=json_body)
        return (
            response.status_code,
            response.headers.get("content-type"),
            response.text,
        )


@pytest.fixture
def aggregator(monkeypatch):
    fake = FakeWorkerLandscapeAggregator(
        datasets={"data_model": ["dataset"]},
        locations={"data_model": {"dataset": "worker"}},
        variables={"data_model": {"dataset": ["variable"]}},
        cdes={
            "data_model": {
                "variable": {
                    "code": "variable",
                    "label": "Variable",
                    "type": "binary",
                    "enumerations": [
                        {"code": 0, "label": "No"},
                        {"code": 1, "label": "Yes"},
                    ],
                    "min": None,
                    "max": None,
                }
            }
        },
        attributes={
            "data_model": DataModelAttributes(tags=[], properties={"property": 1})
        },
    )
    monkeypatch.setattr(endpoints, "get_worker_landscape_aggregator", lambda: fake)
    return fake


def test_datasets_route_contract(aggregator):
    status, content_type, body = asyncio.run(_get("/datasets"))

    assert status == 200
    assert content_type == JSON_CONTENT_TYPE
    assert json.loads(body) == {"data_model": ["dataset"]}


def test_datasets_locations_route_contract(aggregator):
    status, content_type, body = asyncio.run(_get("/datasets_locations"))

    assert status == 200
    assert content_type == JSON_CONTENT_TYPE
    assert json.loads(body) == {"data_model": {"dataset": "worker"}}


def test_datasets_variables_route_contract(aggregator):
    status, content_type, body = asyncio.run(_get("/datasets_variables"))

    assert status == 200
    assert content_type == JSON_CONTENT_TYPE
    assert json.loads(body) == {"data_model": {"dataset": ["variable"]}}


def test_cdes_metadata_route_contract(aggregator):
    status, content_type, body = asyncio.run(_get("/cdes_metadata"))
    # Enumerations are emitted as an ordered code/label array so the integer
    # codes stay true JSON integers on the public API.
    expected = {
        "data_model": {
            "variable": {
                "code": "variable",
                "label": "Variable",
                "type": "binary",
                "enumerations": [
                    {"code": 0, "label": "No"},
                    {"code": 1, "label": "Yes"},
                ],
                "min": None,
                "max": None,
            }
        }
    }

    assert status == 200
    assert content_type == JSON_CONTENT_TYPE
    assert json.loads(body) == expected


def test_data_models_attributes_route_contract(aggregator):
    status, content_type, body = asyncio.run(_get("/data_models_attributes"))
    expected = {"data_model": aggregator._attributes["data_model"].model_dump()}

    assert status == 200
    assert content_type == JSON_CONTENT_TYPE
    assert json.loads(body) == expected


@pytest.mark.parametrize(
    ("path", "expected"),
    [
        (
            "/specifications/inputdata",
            inputdata_specification_dto.model_dump(mode="json"),
        ),
        (
            "/specifications/preprocessing",
            preprocessing_step_specifications_dtos.model_dump(mode="json"),
        ),
        (
            "/specifications/algorithms",
            algorithm_specifications_dtos.model_dump(mode="json"),
        ),
    ],
)
def test_specifications_routes_contract(path, expected):
    status, content_type, body = asyncio.run(_get(path))

    assert status == 200
    assert content_type == JSON_CONTENT_TYPE
    assert json.loads(body) == expected


def test_livez_contract():
    status, _content_type, body = asyncio.run(_get("/livez"))

    assert status == 200
    assert body == ""


def test_healthcheck_contract(monkeypatch):
    monkeypatch.setattr(
        endpoints,
        "get_worker_landscape_aggregator",
        lambda: FakeWorkerLandscapeAggregator(),
    )

    status, _content_type, body = asyncio.run(_get("/healthcheck"))

    assert status == 200
    assert body == ""


def test_wla_route_contract(monkeypatch):
    monkeypatch.setattr(
        endpoints,
        "get_worker_landscape_aggregator",
        lambda: FakeWorkerLandscapeAggregator(),
    )

    status, _content_type, body = asyncio.run(_post("/wla"))

    assert status == 200
    assert body == ""


def _stub_analysis(monkeypatch):
    monkeypatch.setattr(
        analysis_service, "get_worker_landscape_aggregator", lambda: object()
    )
    monkeypatch.setattr(
        analysis_service, "validate_analysis_request", lambda **kwargs: None
    )
    monkeypatch.setattr(
        analysis_service,
        "get_algorithm_execution_strategy",
        lambda dto, *, prepared: _FakeStrategy(),
    )


def test_analysis_success_route_contract(monkeypatch):
    _stub_analysis(monkeypatch)

    status, content_type, body = asyncio.run(
        _post("/analysis", json_body=ANALYSIS_REQUEST)
    )

    assert status == 200
    assert content_type == JSON_CONTENT_TYPE
    assert body == ANALYSIS_SUCCESS_BODY


def test_internal_federated_failure_returns_generic_500(monkeypatch):
    _stub_analysis(monkeypatch)
    error = translate_fedloom_error(FedStateError(FedErrorReason.MODEL_NOT_FITTED))

    class FailingStrategy:
        async def execute(self):
            raise error

    monkeypatch.setattr(
        analysis_service,
        "get_algorithm_execution_strategy",
        lambda dto, *, prepared: FailingStrategy(),
    )

    async def request():
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app, raise_app_exceptions=False),
            base_url="http://controller",
        ) as client:
            return await client.post("/analysis", json=ANALYSIS_REQUEST)

    response = asyncio.run(request())
    assert response.status_code == 500
    assert response.headers["content-type"] == TEXT_CONTENT_TYPE
    assert response.text == "Internal Server Error"
    assert str(error) not in response.text


@pytest.mark.parametrize("request_id", INVALID_REQUEST_IDS)
def test_invalid_request_id_returns_422_before_orchestration(monkeypatch, request_id):
    execute = AsyncMock()
    monkeypatch.setattr(analysis_service, "run_analysis", execute)
    status, content_type, body = asyncio.run(
        _post("/analysis", json_body={**ANALYSIS_REQUEST, "request_id": request_id})
    )
    assert status == 422
    assert content_type == TEXT_CONTENT_TYPE
    assert "body.request_id:" in body
    execute.assert_not_called()


@pytest.mark.parametrize(
    "fields",
    [{}, {"request_id": None}, *({"request_id": value} for value in VALID_REQUEST_IDS)],
)
def test_valid_and_optional_request_ids_reach_orchestration_unchanged(
    monkeypatch, fields
):
    execute = AsyncMock(return_value=ANALYSIS_SUCCESS_BODY)
    monkeypatch.setattr(analysis_service, "run_analysis", execute)
    status, _, body = asyncio.run(
        _post("/analysis", json_body={**ANALYSIS_REQUEST, **fields})
    )
    assert status == 200
    assert body == ANALYSIS_SUCCESS_BODY
    assert execute.await_args.args[0].request_id == fields.get("request_id")


def test_analysis_body_that_does_not_match_the_model_returns_422(monkeypatch):
    _stub_analysis(monkeypatch)

    status, content_type, body = asyncio.run(
        _post("/analysis", json_body={"foo": "bar"})
    )

    assert status == 422
    assert content_type == TEXT_CONTENT_TYPE
    assert body.startswith("Request malformed:")
    assert "body.inputdata: Field required" in body
    assert "body.foo: Extra inputs are not permitted" in body


async def _post_raw(path, content):
    async with controller_client(app) as client:
        response = await client.post(
            path, content=content, headers={"content-type": "application/json"}
        )
        return (
            response.status_code,
            response.headers.get("content-type"),
            response.text,
        )


@pytest.mark.parametrize("path", ["/analysis"])
@pytest.mark.parametrize("raw_body", [b"not-json", b"{", b""])
def test_body_that_is_not_json_returns_422(path, raw_body):
    status, content_type, body = asyncio.run(_post_raw(path, raw_body))

    assert status == 422
    assert content_type == TEXT_CONTENT_TYPE
    assert body.startswith("Request malformed:")


async def _chunks(body):
    yield body[:10]
    yield body[10:]


@pytest.mark.parametrize("send_chunked", [False, True])
def test_request_body_over_the_limit_returns_413(monkeypatch, send_chunked):
    _stub_analysis(monkeypatch)
    body = json.dumps(ANALYSIS_REQUEST).encode()
    monkeypatch.setattr(request_body_limit, "MAX_REQUEST_BODY_BYTES", len(body) - 1)

    status, content_type, text = asyncio.run(
        _post_raw("/analysis", _chunks(body) if send_chunked else body)
    )

    assert status == 413
    assert content_type == TEXT_CONTENT_TYPE
    assert text == (f"Request body is larger than the limit of {len(body) - 1} bytes.")


def test_request_body_at_the_limit_is_accepted(monkeypatch):
    _stub_analysis(monkeypatch)
    body = json.dumps(ANALYSIS_REQUEST).encode()
    monkeypatch.setattr(request_body_limit, "MAX_REQUEST_BODY_BYTES", len(body))

    status, _content_type, text = asyncio.run(_post_raw("/analysis", body))

    assert status == 200
    assert text == ANALYSIS_SUCCESS_BODY


@pytest.mark.parametrize(
    ("build_error", "status", "expected_body"),
    [
        (lambda: BadRequest("bad request"), 400, lambda error: error.message),
        (lambda: FilterError("filter error"), 400, lambda error: error.message),
        (lambda: BadUserInput("bad user input"), 460, lambda error: error.message),
        (
            lambda: translate_fedloom_error(
                FedValueError(FedErrorReason.LOGISTIC_CONVERGENCE_FAILED)
            ),
            462,
            lambda error: (
                "Logistic regression could not converge to a stable solution."
            ),
        ),
        (
            lambda: translate_fedloom_error(
                FedValueError(
                    FedErrorReason.INSUFFICIENT_FOLD_SAMPLES, n_samples=7, n_splits=8
                )
            ),
            460,
            lambda error: (
                "There are too few usable observations for the requested number of "
                "folds. Reduce the number of folds or adjust the filters."
            ),
        ),
        (
            lambda: DataModelUnavailable("worker", "data_model"),
            460,
            lambda error: (
                "Data model 'data_model' is not available in worker: 'worker'."
            ),
        ),
        (
            lambda: DatasetUnavailable("worker", "dataset"),
            460,
            lambda error: "Dataset 'dataset' is not available in worker: 'worker'.",
        ),
        (
            lambda: InsufficientDataError("ignored message"),
            461,
            lambda error: INSUFFICIENT_DATA_MESSAGE,
        ),
        (
            lambda: WorkerMessageTooLargeError("address", "details", 123456),
            413,
            lambda error: error.message,
        ),
        (
            lambda: AnalysisCapacityExceeded(),
            503,
            lambda error: error.message,
        ),
        (
            lambda: ControllerShuttingDownError(),
            503,
            lambda error: error.message,
        ),
        (
            lambda: WorkerUnresponsiveError(),
            512,
            lambda error: error.message,
        ),
        (
            lambda: WorkerTaskTimeoutError(),
            513,
            lambda error: error.message,
        ),
    ],
)
def test_mapped_exceptions_are_served_with_their_status_and_message(
    monkeypatch, build_error, status, expected_body
):
    error = build_error()
    monkeypatch.setattr(
        endpoints,
        "get_worker_landscape_aggregator",
        lambda: _raising_worker_landscape_aggregator(error),
    )

    returned_status, content_type, body = asyncio.run(_get("/datasets"))

    assert returned_status == status
    assert content_type == TEXT_CONTENT_TYPE
    assert body == expected_body(error)
