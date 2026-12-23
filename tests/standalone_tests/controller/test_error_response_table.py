"""Controller errors are one table, not a handler per exception."""

import logging

from fastapi.exceptions import RequestValidationError

from exaflow.controller.http.error_handlers import ERROR_RESPONSES
from exaflow.controller.http.error_handlers import INSUFFICIENT_DATA_ERROR_MESSAGE
from exaflow.controller.http.error_handlers import HTTPStatusCode
from exaflow.controller.http.error_handlers import http_error_body
from exaflow.controller.http.request_body_limit import RequestBodyTooLargeError
from exaflow.controller.services.api.analysis_request_validator import BadRequest
from exaflow.controller.services.errors import ControllerShuttingDownError
from exaflow.controller.services.errors import FlowerCapacityError
from exaflow.controller.services.errors import FlowerExecutionLostError
from exaflow.controller.services.errors import FlowerUnavailableError
from exaflow.controller.services.errors import WorkerTaskTimeoutError
from exaflow.controller.services.errors import WorkerUnresponsiveError
from exaflow.controller.worker_client.app import WorkerMessageTooLargeError
from exaflow.data_filters import FilterError
from exaflow.worker_communication import AnalysisExecutionError
from exaflow.worker_communication import BadUserInput
from exaflow.worker_communication import DataModelUnavailable
from exaflow.worker_communication import DatasetUnavailable
from exaflow.worker_communication import InsufficientDataError


def test_error_responses_are_one_table():
    assert not hasattr(HTTPStatusCode, "UNEXPECTED_ERROR")
    assert ERROR_RESPONSES == {
        FlowerExecutionLostError: (
            HTTPStatusCode.ANALYSIS_EXECUTION_ERROR,
            logging.INFO,
        ),
        FlowerCapacityError: (HTTPStatusCode.TOO_MANY_REQUESTS, logging.INFO),
        FlowerUnavailableError: (HTTPStatusCode.SERVICE_UNAVAILABLE, logging.INFO),
        ControllerShuttingDownError: (
            HTTPStatusCode.SERVICE_UNAVAILABLE,
            logging.INFO,
        ),
        BadRequest: (HTTPStatusCode.BAD_REQUEST, logging.INFO),
        RequestValidationError: (
            HTTPStatusCode.UNPROCESSABLE_CONTENT,
            logging.INFO,
        ),
        FilterError: (HTTPStatusCode.BAD_REQUEST, logging.INFO),
        BadUserInput: (HTTPStatusCode.BAD_USER_INPUT, logging.INFO),
        AnalysisExecutionError: (
            HTTPStatusCode.ANALYSIS_EXECUTION_ERROR,
            logging.INFO,
        ),
        DataModelUnavailable: (HTTPStatusCode.BAD_USER_INPUT, logging.INFO),
        DatasetUnavailable: (HTTPStatusCode.BAD_USER_INPUT, logging.INFO),
        InsufficientDataError: (
            HTTPStatusCode.INSUFFICIENT_DATA_ERROR,
            logging.INFO,
        ),
        RequestBodyTooLargeError: (HTTPStatusCode.CONTENT_TOO_LARGE, logging.INFO),
        WorkerMessageTooLargeError: (HTTPStatusCode.CONTENT_TOO_LARGE, logging.ERROR),
        WorkerUnresponsiveError: (
            HTTPStatusCode.WORKER_UNRESPONSIVE_ALGORITHM_EXECUTION_ERROR,
            logging.ERROR,
        ),
        WorkerTaskTimeoutError: (
            HTTPStatusCode.WORKER_TASK_TIMEOUT_ALGORITHM_EXECUTION_ERROR,
            logging.ERROR,
        ),
    }


def test_insufficient_data_keeps_its_fixed_message():
    error = InsufficientDataError("row count")
    assert http_error_body(error) == INSUFFICIENT_DATA_ERROR_MESSAGE
    assert http_error_body(BadRequest("bad request")) == "bad request"
