"""Execution ownership, admission and cleanup for a dedicated SuperLink."""

import asyncio
import logging
from dataclasses import dataclass
from dataclasses import field
from datetime import datetime
from datetime import timezone
from enum import Enum
from typing import Literal
from uuid import UUID

from pydantic import AwareDatetime
from pydantic import BaseModel
from pydantic import ConfigDict
from pydantic import Field
from pydantic import PositiveInt
from pydantic import model_validator

from exaflower.algorithm_input import AlgorithmInput
from exaflower.algorithm_input import Role
from exaflower.coordinator import CoordinatorSettings
from exaflower.coordinator.cli import FlowerCLI
from exaflower.coordinator.cli import SubmissionNotAttempted
from exaflower.registry import resolve

LOGGER = logging.getLogger(__name__)


Counts = dict[str, dict[Role, PositiveInt]]


class ExecutionRequest(AlgorithmInput):
    request_id: str = Field(min_length=1)
    deadline: AwareDatetime
    participants: dict[str, list[Role]]

    @model_validator(mode="after")
    def check_inputs(self):
        algorithm = resolve(self.algorithm.name)
        roles = set()
        for worker, assigned in self.participants.items():
            if not worker or not assigned or len(set(assigned)) != len(assigned):
                raise ValueError("Invalid worker assignment")
            roles.update(assigned)
        expected = {"training"}
        if algorithm.requires_validation:
            expected.add("validation")
        if roles != expected:
            raise ValueError("Invalid execution roles")
        self.algorithm.parameters = algorithm.with_defaults(self.algorithm.parameters)
        return self


class Completion(BaseModel):
    model_config = ConfigDict(extra="forbid")
    algorithm: str
    counts: Counts
    result: dict


class Status(BaseModel):
    state: Literal["pending", "running", "succeeded", "failed", "cancelled"] = "pending"
    result: dict | None = None


class ExecutionState(Enum):
    PENDING = "pending"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    CANCELLED = "cancelled"
    UNCONFIRMED = "unconfirmed"


@dataclass
class Execution:
    request: ExecutionRequest
    attempt: UUID
    state: ExecutionState = ExecutionState.PENDING
    completion: Completion | None = None
    cancel: asyncio.Event = field(default_factory=asyncio.Event)
    task: asyncio.Task | None = None

    @property
    def occupied(self) -> bool:
        return self.state in {
            ExecutionState.PENDING,
            ExecutionState.RUNNING,
            ExecutionState.UNCONFIRMED,
        }

    @property
    def status(self) -> Status:
        if self.state is ExecutionState.UNCONFIRMED:
            return Status(state="failed")
        if self.state is ExecutionState.SUCCEEDED:
            return Status(state="succeeded", result=self.completion.result)
        return Status(state=self.state.value)

    async def run(self, cli, context_id, config):
        if self.cancel.is_set():
            self.state = ExecutionState.CANCELLED
            return
        run_id = None
        try:
            remaining = (
                self.request.deadline - datetime.now(timezone.utc)
            ).total_seconds()
            async with asyncio.timeout(remaining):
                run_id = await self._submit(cli, context_id)
                if run_id is None:
                    return
                outcome = await self._poll(cli, run_id, config.execution.poll_interval)
                if outcome is not None:
                    self.state = outcome
                    run_id = None
        except asyncio.CancelledError:
            self.state = ExecutionState.UNCONFIRMED
            raise
        except Exception as exc:
            self.state = ExecutionState.UNCONFIRMED
            LOGGER.error(
                "Flower execution %s failed (%s)", context_id, type(exc).__name__
            )
        finally:
            if run_id is not None:
                await self._stop(cli, run_id, context_id, config.superlink.cli_timeout)
            if self.state is ExecutionState.UNCONFIRMED:
                LOGGER.error(
                    "Flower execution %s could not be confirmed stopped. "
                    "Capacity reserved until a successful runtime reset or restart.",
                    context_id,
                )

    async def _submit(self, cli, context_id):
        try:
            run_id = await cli.start(context_id, self.request, self.attempt)
        except SubmissionNotAttempted:
            self.state = ExecutionState.FAILED
            LOGGER.error("Flower execution %s could not be submitted", context_id)
            return None
        self.state = ExecutionState.RUNNING
        return run_id

    async def _poll(self, cli, run_id, interval) -> ExecutionState | None:
        # A cancellation request still needs a confirmed stop.
        while not self.cancel.is_set():
            try:
                await asyncio.wait_for(self.cancel.wait(), interval)
                break
            except TimeoutError:
                pass
            state = await cli.status(run_id)
            if state in {"pending", "starting", "running"}:
                continue
            if not state.startswith("finished:"):
                raise RuntimeError("Unknown Flower run status")
            if self.cancel.is_set():
                return ExecutionState.CANCELLED
            if state == "finished:completed" and self.completion is not None:
                return ExecutionState.SUCCEEDED
            return ExecutionState.FAILED
        return None

    async def _stop(self, cli, run_id, context_id, timeout):
        try:
            async with asyncio.timeout(timeout):
                await cli.cancel(run_id)
        except Exception as exc:
            self.state = ExecutionState.UNCONFIRMED
            LOGGER.error("Flower stop %s failed (%s)", context_id, type(exc).__name__)
        else:
            self.state = (
                ExecutionState.CANCELLED
                if self.state is ExecutionState.RUNNING
                else ExecutionState.FAILED
            )


class ExecutionError(Exception):
    def __init__(self, status_code: int, message: str):
        super().__init__(message)
        self.status_code = status_code


class ExecutionManager:
    def __init__(self, config: CoordinatorSettings, cli: FlowerCLI):
        self.config = config
        self.cli = cli
        self.records: dict[UUID, Execution] = {}
        self.controller: UUID | None = None
        self.retired: set[UUID] = set()
        self.reset_lock = asyncio.Lock()
        self.admitting = False

    async def initialize(self):
        async with asyncio.timeout(3 * self.config.superlink.cli_timeout):
            self.generation = await self.cli.initialize()
            await self.cli.stop_outstanding()
            self.check_backend()
        self.admitting = True

    async def _stop_tasks(self):
        pending = []
        for record in self.records.values():
            if record.task and not record.task.done():
                record.cancel.set()
                pending.append(record.task)
        await asyncio.gather(*pending)

    async def shutdown(self):
        self.admitting = False
        async with asyncio.timeout(2 * self.config.superlink.cli_timeout):
            await self._stop_tasks()

    def check_backend(self):
        try:
            if self.cli.generation() == self.generation:
                return
        except OSError as exc:
            raise ExecutionError(503, "SuperLink unavailable") from exc
        raise ExecutionError(503, "SuperLink restarted")

    def check_ready(self):
        self.check_backend()
        if not self.admitting:
            raise ExecutionError(503, "Flower cleanup pending")

    async def reset(self, controller_id: UUID):
        async with self.reset_lock:
            self.check_backend()
            if controller_id in self.retired:
                raise ExecutionError(409, "Retired controller")
            if controller_id == self.controller:
                self.check_ready()
                return
            self.admitting = False
            try:
                async with asyncio.timeout(3 * self.config.superlink.cli_timeout):
                    await self._stop_tasks()
                    await self.cli.stop_outstanding()
                    self.check_backend()
            except Exception as exc:
                LOGGER.error(
                    "Flower reset failed (%s). Admission closed.", type(exc).__name__
                )
                raise ExecutionError(503, "Flower cleanup failed") from exc
            self.records.clear()
            if self.controller is not None:
                self.retired.add(self.controller)
            self.controller = controller_id
            self.admitting = True

    def _lookup(self, context_id: UUID, attempt: UUID) -> Execution:
        record = self.records.get(context_id)
        if record is None:
            raise ExecutionError(404, "Unknown execution")
        if record.attempt != attempt:
            raise ExecutionError(409, "Stale execution")
        return record

    def _check_controller(self, controller_id: UUID):
        if self.controller is not None and controller_id != self.controller:
            raise ExecutionError(409, "Retired controller")

    def start(
        self,
        context_id: UUID,
        controller_id: UUID,
        attempt: UUID,
        request: ExecutionRequest,
    ) -> Status:
        self.check_ready()
        self._check_controller(controller_id)
        if context_id in self.records:
            record = self._lookup(context_id, attempt)
            if request != record.request:
                raise ExecutionError(409, "Conflicting execution")
            return record.status
        if request.deadline <= datetime.now(timezone.utc):
            raise ExecutionError(408, "Deadline expired")
        # No await between the capacity check and reservation.
        if (
            sum(r.occupied for r in self.records.values())
            >= self.config.execution.max_concurrent_runs
        ):
            raise ExecutionError(429, "flower_capacity_exceeded")
        # A restarted coordinator already drained its dedicated SuperLink.
        self.controller = controller_id
        record = self.records[context_id] = Execution(request, attempt)
        loop = asyncio.get_running_loop()
        record.task = loop.create_task(record.run(self.cli, context_id, self.config))

        def expire():
            if self.records.get(context_id) is record and not record.occupied:
                self.records.pop(context_id)

        record.task.add_done_callback(
            lambda _: loop.call_later(self.config.execution.retention, expire)
        )
        return record.status

    def status(self, context_id: UUID, controller_id: UUID, attempt: UUID) -> Status:
        try:
            self.check_backend()
        except ExecutionError as exc:
            raise ExecutionError(410, "Flower execution lost") from exc
        self._check_controller(controller_id)
        return self._lookup(context_id, attempt).status

    def cancel(self, context_id: UUID, controller_id: UUID, attempt: UUID) -> Status:
        self._check_controller(controller_id)
        record = self._lookup(context_id, attempt)
        record.cancel.set()
        return record.status

    def complete(self, context_id: UUID, attempt: UUID, report: Completion):
        self.check_backend()
        record = self._lookup(context_id, attempt)
        if record.cancel.is_set() or record.state not in {
            ExecutionState.PENDING,
            ExecutionState.RUNNING,
        }:
            raise ExecutionError(409, "Inactive execution")
        inputs = record.request
        if (
            report.algorithm != inputs.algorithm.name
            or report.counts.keys() != inputs.participants.keys()
            or any(
                rows.keys() != set(inputs.participants[worker])
                for worker, rows in report.counts.items()
            )
        ):
            raise ExecutionError(422, "Unexpected algorithm, participants or roles")
        if record.completion is not None and record.completion != report:
            raise ExecutionError(409, "Conflicting result")
        record.completion = report
