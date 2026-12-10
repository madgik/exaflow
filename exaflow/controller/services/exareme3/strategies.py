from typing import Any
from typing import List

import grpc

from exaflow import exareme3_algorithm_classes
from exaflow import exareme3_preprocessing_step_classes
from exaflow.aggregation_clients.controller_aggregation_client import (
    ControllerAggregationClient,
)
from exaflow.algorithms.exareme3.utils.error_translation import translate_fedloom_error
from exaflow.algorithms.fedloom.exceptions import FedError
from exaflow.algorithms.utils.inputdata_utils import Inputdata
from exaflow.controller import config as controller_config
from exaflow.controller.federation_info_logs import log_experiment_execution
from exaflow.controller.services.analysis_execution import run_blocking
from exaflow.controller.services.controller_shutdown import SHUTDOWN_CLEANUP_TIMEOUT
from exaflow.controller.services.controller_shutdown import controller_is_shutting_down
from exaflow.controller.services.errors import ControllerShuttingDownError
from exaflow.controller.services.exareme3 import Exareme3Controller
from exaflow.controller.services.exareme3.algorithm_flow_engine_interface import (
    Exareme3AlgorithmFlowEngineInterface,
)
from exaflow.controller.services.exareme3.tasks_handler import Exareme3TasksHandler
from exaflow.controller.services.strategy_interface import AlgorithmExecutionStrategyI
from exaflow.protos.aggregation_server import aggregation_server_pb2 as agg_pb2


class Exareme3Strategy(AlgorithmExecutionStrategyI):
    _controller: Exareme3Controller
    _worker_tasks_handlers: List[Exareme3TasksHandler]

    @staticmethod
    def _run_preprocessing_steps(
        inputdata: Inputdata,
        metadata: dict,
        preprocessing: Any,
    ) -> tuple[Inputdata, dict]:
        transformed_inputdata = inputdata
        transformed_metadata = metadata
        for step in preprocessing or []:
            preprocessing_step_name = step.name
            preprocessing_step_params = step.parameters
            preprocessing_step_cls = exareme3_preprocessing_step_classes[
                preprocessing_step_name
            ]
            step_inputdata = transformed_inputdata
            step_metadata = transformed_metadata
            preprocessing_step = preprocessing_step_cls(
                params=preprocessing_step_params,
            )
            preprocessing_step.validate_params(
                inputdata=step_inputdata,
                metadata=step_metadata,
            )
            transformed_variables = preprocessing_step.transform_variables(
                variables=list(step_inputdata.variables),
            )
            transformed_inputdata = step_inputdata.model_copy(
                update={"variables": transformed_variables}
            )
            transformed_metadata = preprocessing_step.transform_metadata(
                metadata=step_metadata,
            )
        return transformed_inputdata, transformed_metadata

    async def execute(self) -> str:
        try:
            return await self._execute()
        except FedError as exc:
            raise translate_fedloom_error(exc) from exc

    async def _execute(self) -> str:
        # Requests name datasets by label; workers filter on the stored codes.
        request_inputdata = self._analysis_request_dto.inputdata
        wla = self._controller.worker_landscape_aggregator
        source_inputdata = Inputdata(
            data_model=request_inputdata.data_model,
            datasets=wla.get_dataset_codes(
                request_inputdata.data_model, request_inputdata.datasets
            ),
            validation_datasets=(
                wla.get_dataset_codes(
                    request_inputdata.data_model, request_inputdata.validation_datasets
                )
                if request_inputdata.validation_datasets
                else None
            ),
            filters=self._analysis_request_dto.inputdata.filters,
            variables=self._analysis_request_dto.inputdata.variables,
        )
        variable_names = self._analysis_request_dto.inputdata.variables
        metadata = self._controller.worker_landscape_aggregator.get_metadata(
            data_model=source_inputdata.data_model,
            variable_names=variable_names,
        )

        preprocessing_steps = self._analysis_request_dto.preprocessing or []
        transformed_inputdata, transformed_metadata = self._run_preprocessing_steps(
            inputdata=source_inputdata,
            metadata=metadata,
            preprocessing=preprocessing_steps,
        )
        preprocessing_payload = [step.model_dump() for step in preprocessing_steps]

        engine = Exareme3AlgorithmFlowEngineInterface(
            request_id=self._request_id,
            context_id=self._context_id,
            tasks_handlers=self._worker_tasks_handlers,
            inputdata=source_inputdata,
            metadata=metadata,
            preprocessing=preprocessing_payload,
        )
        algorithm_cls = exareme3_algorithm_classes[self._algorithm_name]
        algorithm = algorithm_cls(
            engine=engine,
            logger=self._logger,
            inputdata=transformed_inputdata,
            x=self._analysis_request_dto.algorithm.x,
            y=self._analysis_request_dto.algorithm.y,
            metadata=transformed_metadata,
            parameters=self._analysis_request_dto.algorithm.parameters,
        )
        log_experiment_execution(
            self._logger,
            self._request_id,
            self._context_id,
            self._algorithm_name,
            transformed_inputdata.datasets,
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


class Exareme3WithAggregationServerStrategy(Exareme3Strategy):
    async def execute(self) -> str:
        agg_dns = (
            getattr(getattr(controller_config, "aggregation_server", {}), "dns", None)
            or None
        )
        with ControllerAggregationClient(
            self._request_id,
            context_id=self._context_id,
            aggregator_dns=agg_dns,
            max_message_mb=controller_config.grpc.max_message_mb,
        ) as agg_client:
            # Set inside the thread so a cancel during configure still cleans up.
            configured = False

            deadline = self._controller.task_timeout
            cleanup_deadline = deadline

            def _configure():
                nonlocal configured, cleanup_deadline
                try:
                    status = agg_client.configure(
                        num_workers=len(self._worker_tasks_handlers),
                        timeout=deadline,
                    )
                except (grpc.RpcError, ControllerShuttingDownError):
                    # The response was lost. This client may still own the
                    # context: Cleanup repeats the ownership token sent with
                    # Configure, and the server deletes only on a match. A
                    # duplicate request's token does not. The server is already
                    # slow or gone, so do not wait a second full deadline.
                    configured = True
                    cleanup_deadline = SHUTDOWN_CLEANUP_TIMEOUT
                    raise
                configured = status == agg_pb2.Status.OK
                return status

            try:
                status = await run_blocking(_configure)
                if status != agg_pb2.Status.OK:
                    raise RuntimeError(
                        f"AggregationServer refused to configure: {status}"
                    )
                self._logger.debug(f"Aggregation configured: {status}")
                return await super().execute()
            finally:
                # Clean up only a context this request configured:
                # ALREADY_CONFIGURED means another request with the same id owns
                # it. Runs only after configure/run have finished, including
                # when the request task was cancelled while algorithm.run was
                # still in flight.
                if configured:
                    cleanup_timeout = (
                        SHUTDOWN_CLEANUP_TIMEOUT
                        if controller_is_shutting_down()
                        else cleanup_deadline
                    )
                    cleanup_status = await run_blocking(
                        agg_client.cleanup, cleanup_timeout
                    )
                    self._logger.debug(
                        f"Aggregation cleanup response: {cleanup_status}"
                    )
