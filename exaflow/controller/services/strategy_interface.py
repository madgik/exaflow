from abc import ABC
from abc import abstractmethod
from contextlib import nullcontext
from logging import Logger
from typing import List
from uuid import uuid4

from exaflow.controller import logger as ctrl_logger
from exaflow.controller.services.aggregation_context import aggregation_context
from exaflow.controller.services.api.analysis_request_dtos import AnalysisRequestDTO
from exaflow.controller.services.api.analysis_request_validator import PreparedAnalysis
from exaflow.controller.services.controller_interface import ControllerI
from exaflow.controller.services.tasks_handler_interface import TasksHandlerI


class AlgorithmExecutionStrategyI(ABC):
    """
    The AlgorithmExecutionStrategy holds algorithm execution specific information. It is created and deleted
    along with the algorithm execution lifecycle.
    The Controller class is passed in the strategy init method, and it is used to allow the strategy to use some
    algorithm execution independent variables.
    """

    _controller: ControllerI
    _algorithm_name: str
    _analysis_request_dto: AnalysisRequestDTO
    _request_id: str
    _context_id: str
    _logger: Logger
    _worker_tasks_handlers: List[TasksHandlerI]

    def __init__(
        self,
        controller: ControllerI,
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
        self._context_id = uuid4().hex
        self._logger = ctrl_logger.get_request_logger(self._request_id)
        self._worker_tasks_handlers = self._controller.get_worker_tasks_handlers(
            self._analysis_request_dto.inputdata.data_model,
            self._analysis_request_dto.inputdata.datasets,
            self._request_id,
        )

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
