from typing import List

from exaflow import exareme3_algorithm_classes
from exaflow.algorithms.exareme3.utils.error_translation import translate_fedloom_error
from exaflow.algorithms.fedloom.exceptions import FedError
from exaflow.controller.federation_info_logs import log_experiment_execution
from exaflow.controller.services.analysis_execution import run_blocking
from exaflow.controller.services.exareme3 import Exareme3Controller
from exaflow.controller.services.exareme3.algorithm_flow_engine_interface import (
    Exareme3AlgorithmFlowEngineInterface,
)
from exaflow.controller.services.exareme3.tasks_handler import Exareme3TasksHandler
from exaflow.controller.services.strategy_interface import AlgorithmExecutionStrategyI


class Exareme3Strategy(AlgorithmExecutionStrategyI):
    _controller: Exareme3Controller
    _worker_tasks_handlers: List[Exareme3TasksHandler]

    async def execute(self) -> str:
        async with self._aggregation_context(self._controller.task_timeout):
            try:
                return await self._execute()
            except FedError as exc:
                raise translate_fedloom_error(exc) from exc

    async def _execute(self) -> str:
        prepared = self._prepared
        engine = Exareme3AlgorithmFlowEngineInterface(
            request_id=self._request_id,
            context_id=self._context_id,
            tasks_handlers=self._worker_tasks_handlers,
            inputdata=prepared.source_inputdata,
            metadata={
                name: cde.model_dump() for name, cde in prepared.source_cdes.items()
            },
            preprocessing=self._preprocessing_payload(),
        )
        algorithm_cls = exareme3_algorithm_classes[self._algorithm_name]
        algorithm = algorithm_cls(
            engine=engine,
            logger=self._logger,
            inputdata=prepared.transformed_inputdata,
            x=self._analysis_request_dto.algorithm.x,
            y=self._analysis_request_dto.algorithm.y,
            metadata={
                name: cde.model_dump()
                for name, cde in prepared.transformed_cdes.items()
            },
            parameters=self._analysis_request_dto.algorithm.parameters,
        )
        log_experiment_execution(
            self._logger,
            self._request_id,
            self._context_id,
            self._algorithm_name,
            self._analysis_request_dto.inputdata.datasets,
            self._analysis_request_dto.algorithm.parameters,
            [h.worker_id for h in self._worker_tasks_handlers],
        )
        # Worker calls block. Run them on the analysis pool so /livez stays
        # responsive. Wait for the thread on cancel so cleanup cannot race it.
        result = await run_blocking(algorithm.run)
        self._logger.info(
            f"Execution completed: {self._algorithm_name} ({self._request_id})"
        )
        return result.model_dump_json()
