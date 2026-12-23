class WorkerUnresponsiveError(Exception):
    def __init__(self):
        message = (
            "One of the workers participating in the algorithm execution "
            "stopped responding"
        )
        super().__init__(message)
        self.message = message


class WorkerTaskTimeoutError(Exception):
    def __init__(self):
        message = (
            f"One of the worker tasks in the algorithm execution took longer to finish than "
            f"the timeout. This could be caused by a high load or by an experiment with "
            f"too much data. Please try again or increase the timeout."
        )
        super().__init__(message)
        self.message = message


class ControllerShuttingDownError(Exception):
    def __init__(self):
        message = (
            "The controller is shutting down, so this analysis was stopped. "
            "Please try again in a few minutes."
        )
        super().__init__(message)
        self.message = message


class FlowerExecutionLostError(Exception):
    message = "Flower execution lost after a runtime restart."


class FlowerCapacityError(Exception):
    message = "flower_capacity_exceeded"


class FlowerUnavailableError(Exception):
    message = "Flower execution is unavailable."

    def __init__(self):
        super().__init__(self.message)
