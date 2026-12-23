from abc import ABC
from abc import abstractmethod
from contextlib import nullcontext
from logging import Logger
from typing import Sequence
from uuid import uuid4

from exaflow.controller import logger as ctrl_logger
from exaflow.controller.services.aggregation_context import aggregation_context
from exaflow.controller.services.api.analysis_request_dtos import AnalysisRequestDTO
from exaflow.controller.services.api.analysis_request_validator import PreparedAnalysis
from exaflow.controller.services.controller import Controller
from exaflow.controller.worker_client.tasks_handler import Exareme3Tasks
from exaflow.controller.worker_client.tasks_handler import FlowerTasks


class AlgorithmExecutionStrategyI(ABC):
    """Request context and participating workers shared by execution strategies."""

    _include_validation = False
    _controller: Controller
    _algorithm_name: str
    _analysis_request_dto: AnalysisRequestDTO
    _request_id: str
    _context_id: str
    _logger: Logger
    _worker_tasks_handlers: Sequence[Exareme3Tasks | FlowerTasks]

    def __init__(
        self,
        controller: Controller,
        analysis_request_dto: AnalysisRequestDTO,
        *,
        prepared: PreparedAnalysis,
        needs_aggregation: bool,
    ):
        self._controller = controller
        self._prepared = prepared
        self._needs_aggregation = needs_aggregation
        self._analysis_request_dto = analysis_request_dto
        self._algorithm_name = analysis_request_dto.algorithm.name
        self._request_id = self._analysis_request_dto.request_id
        self._context_id = self._new_context_id()
        self._logger = ctrl_logger.get_request_logger(self._request_id)
        inputs = analysis_request_dto.inputdata
        datasets = inputs.datasets
        if self._include_validation:
            datasets = datasets + (inputs.validation_datasets or [])
        self._worker_tasks_handlers = self._controller.get_worker_tasks_handlers(
            inputs.data_model,
            datasets,
            self._request_id,
        )

    @staticmethod
    def _new_context_id() -> str:
        return uuid4().hex

    def _preprocessing_payload(self):
        return [
            step.model_dump() for step in self._analysis_request_dto.preprocessing or []
        ]

    def _aggregation_context(self, task_timeout: float):
        if not self._needs_aggregation:
            return nullcontext()
        return aggregation_context(
            request_id=self._request_id,
            context_id=self._context_id,
            num_workers=len(self._worker_tasks_handlers),
            task_timeout=task_timeout,
            logger=self._logger,
        )

    @abstractmethod
    async def execute(
        self,
    ) -> str:
        pass
