"""Resolve a request's workers from a single landscape snapshot."""

from dataclasses import dataclass

from exaflow.controller import logger as ctrl_logger
from exaflow.controller.services import WorkerLandscapeAggregator
from exaflow.controller.worker_client.tasks_handler import WorkerTasksHandler


@dataclass(frozen=True)
class Controller:
    worker_landscape_aggregator: WorkerLandscapeAggregator
    task_timeout: int

    def get_worker_tasks_handlers(
        self, data_model: str, datasets: list[str], request_id: str
    ) -> list[WorkerTasksHandler]:
        workers = (
            self.worker_landscape_aggregator.get_workers_info_with_any_of_datasets(
                data_model, datasets
            )
        )
        logger = ctrl_logger.get_request_logger(request_id)
        return [
            WorkerTasksHandler(worker.socket_addr, logger, worker_id=worker.id)
            for worker in workers
        ]


_controller: Controller | None = None


def set_controller(controller: Controller):
    global _controller
    _controller = controller


def get_controller() -> Controller:
    if _controller is None:
        raise ValueError("Controller has not been initialized.")
    return _controller
