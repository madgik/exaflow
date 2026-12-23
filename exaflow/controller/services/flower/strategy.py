"""Prepare worker-local data and run one Flower execution."""

import asyncio
import json
from datetime import datetime
from datetime import timedelta
from datetime import timezone
from typing import Sequence
from uuid import uuid4

from exaflow.controller.services.flower import client
from exaflow.controller.services.flower.settings import settings
from exaflow.controller.services.strategy_interface import AlgorithmExecutionStrategyI
from exaflow.controller.worker_client.tasks_handler import FlowerTasks
from exaflow.controller.worker_client.tasks_handler import translate_worker_error
from exaflow.worker_communication import AnalysisExecutionError
from exaflow.worker_communication import BadUserInput
from exaflow.worker_communication import FlowerPreparation


class FlowerStrategy(AlgorithmExecutionStrategyI):
    _worker_tasks_handlers: Sequence[FlowerTasks]

    _include_validation = True

    @staticmethod
    def _new_context_id() -> str:
        return str(uuid4())

    def _preparations(self, algorithm, metadata, deadline):
        inputs = self._analysis_request_dto.inputdata
        source = self._prepared.source_inputdata
        landscape = self._controller.worker_landscape_aggregator

        def local_codes(worker, labels):
            if not labels:
                return []
            try:
                selected = landscape.get_worker_specific_datasets(
                    worker, inputs.data_model, labels
                )
                return landscape.get_dataset_codes(inputs.data_model, selected) or []
            except (KeyError, ValueError) as exc:
                raise BadUserInput(
                    "Dataset locations changed during Flower preparation."
                ) from exc

        preprocessing = self._preprocessing_payload()
        preparations = {}
        training_codes = []
        validation_codes = []
        for handler in self._worker_tasks_handlers:
            worker = handler.worker_id
            training = local_codes(worker, inputs.datasets)
            validation = local_codes(worker, inputs.validation_datasets)
            if not (training or validation):
                raise BadUserInput(
                    "Dataset locations changed during Flower preparation."
                )
            training_codes.extend(training)
            validation_codes.extend(validation)
            preparations[worker] = FlowerPreparation(
                context_id=self._context_id,
                inputdata=source.model_copy(
                    update={
                        "datasets": training,
                        "validation_datasets": validation or None,
                    }
                ),
                algorithm=algorithm,
                source_metadata=self._prepared.source_cdes,
                preprocessing=preprocessing,
                metadata=metadata,
                expires_at=deadline,
            )
        # The landscape may have refreshed since input validation.
        if sorted(training_codes) != sorted(source.datasets) or sorted(
            validation_codes
        ) != sorted(source.validation_datasets or []):
            raise BadUserInput("Incomplete Flower dataset coverage.")
        return preparations

    async def _prepare(self, handler: FlowerTasks, preparation: FlowerPreparation):
        remaining = (
            preparation.expires_at - datetime.now(timezone.utc)
        ).total_seconds()
        if remaining <= 0:
            raise AnalysisExecutionError("Flower preparation timed out.")
        try:
            receipt = await handler.prepare_flower(
                self._request_id,
                preparation,
                min(remaining, self._controller.task_timeout),
            )
        except Exception as exc:
            error = translate_worker_error(exc)
            if error is exc:
                raise
            raise error from exc
        if receipt.worker_id != handler.worker_id or sorted(receipt.roles) != sorted(
            preparation.datasets_by_role
        ):
            raise AnalysisExecutionError(
                "Unexpected Flower preparation worker or roles."
            )
        return list(receipt.roles)

    async def execute(self):
        algorithm = self._analysis_request_dto.algorithm
        deadline = datetime.now(timezone.utc) + timedelta(seconds=settings.timeout)
        metadata = {
            name: self._prepared.transformed_cdes[name]
            for name in (algorithm.x or []) + (algorithm.y or [])
        }
        request = algorithm.model_dump(mode="json")
        preparations = self._preparations(request, metadata, deadline)
        timeout = min(self._controller.task_timeout, settings.timeout)
        async with self._aggregation_context(timeout):
            tasks = {
                handler.worker_id: asyncio.create_task(
                    self._prepare(handler, preparations[handler.worker_id])
                )
                for handler in self._worker_tasks_handlers
            }
            try:
                await asyncio.gather(*tasks.values())
            except BaseException:
                for task in tasks.values():
                    task.cancel()
                await asyncio.gather(*tasks.values(), return_exceptions=True)
                raise

        remaining = (deadline - datetime.now(timezone.utc)).total_seconds()
        if remaining <= 0:
            raise AnalysisExecutionError("Flower preparation timed out.")
        payload = {
            "request_id": self._request_id,
            "algorithm": request,
            "metadata": {
                name: cde.model_dump(mode="json") for name, cde in metadata.items()
            },
            "participants": {worker: task.result() for worker, task in tasks.items()},
            "deadline": deadline.isoformat(),
        }
        result = await client.execute(self._context_id, payload, remaining)
        return json.dumps(result, allow_nan=False)
