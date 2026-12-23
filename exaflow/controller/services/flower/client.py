"""Private coordinator HTTP boundary. Only transient status reads are retried."""

import asyncio
import logging
from typing import Literal
from uuid import uuid4

import httpx
from pydantic import BaseModel
from pydantic import ConfigDict
from pydantic import ValidationError

from exaflow.controller.services.errors import FlowerCapacityError
from exaflow.controller.services.errors import FlowerExecutionLostError
from exaflow.controller.services.errors import FlowerUnavailableError
from exaflow.controller.services.flower.settings import settings
from exaflow.worker_communication import AnalysisExecutionError
from exaflow.worker_communication import BadUserInput

CONTROLLER_ID = str(uuid4())


async def reset():
    """Wait for coordinator readiness, then send one reset per controller startup."""
    async with httpx.AsyncClient(
        base_url=settings.coordinator_url, trust_env=False
    ) as client:
        async with asyncio.timeout(settings.timeout):
            while True:
                try:
                    if (await client.get("/readyz")).is_success:
                        break
                except httpx.TransportError:
                    pass
                await asyncio.sleep(1)
            response = await client.post(
                "/runtime/reset",
                headers={"controller-id": CONTROLLER_ID},
                timeout=settings.timeout,
            )
            response.raise_for_status()


class Status(BaseModel):
    state: Literal["pending", "running", "succeeded", "failed", "cancelled"]
    result: dict | None = None


async def _read(client, path):
    for delay in (0, 0.5, 1):
        await asyncio.sleep(delay)
        try:
            response = await client.get(path)
        except (
            httpx.NetworkError,
            httpx.RemoteProtocolError,
            httpx.ConnectTimeout,
            httpx.ReadTimeout,
        ):
            if delay == 1:
                raise
            continue
        if response.status_code in {502, 503, 504} and delay != 1:
            try:
                status = Status.model_validate_json(response.content)
            except ValidationError:
                continue
            if status.state not in {"failed", "cancelled"}:
                continue
            return status
        if response.status_code in {404, 409, 410}:
            raise FlowerExecutionLostError()
        return Status.model_validate_json(response.raise_for_status().content)


async def execute(context_id, payload, timeout):
    path = f"/executions/{context_id}"
    async with httpx.AsyncClient(
        base_url=settings.coordinator_url,
        timeout=10,
        trust_env=False,
        headers={"controller-id": CONTROLLER_ID, "flower-attempt": str(uuid4())},
    ) as client:
        started = False
        try:
            async with asyncio.timeout(timeout):
                start = await client.post(path, json=payload)
                if start.status_code == 429:
                    raise FlowerCapacityError()
                if start.status_code == 422:
                    raise BadUserInput(
                        "The Flower coordinator rejected the execution request."
                    )
                if start.status_code == 408:
                    raise AnalysisExecutionError("Flower execution timed out.")
                start.raise_for_status()
                started = True
                status = Status.model_validate_json(start.content)
                while status.state in {"pending", "running"}:
                    await asyncio.sleep(1)
                    status = await _read(client, path)
                if status.state != "succeeded" or status.result is None:
                    raise AnalysisExecutionError(
                        "Flower execution failed or was cancelled."
                    )
                return status.result
        except (
            TimeoutError,
            asyncio.CancelledError,
            httpx.HTTPError,
            ValidationError,
        ) as exc:
            if started or isinstance(
                exc,
                (
                    TimeoutError,
                    asyncio.CancelledError,
                    httpx.TimeoutException,
                    httpx.ReadError,
                    httpx.WriteError,
                    httpx.RemoteProtocolError,
                ),
            ):
                try:
                    (await client.post(path + "/cancel", timeout=5)).raise_for_status()
                except httpx.HTTPError as cancel_error:
                    logging.getLogger(__name__).warning(
                        "Flower cancel failed (%s)", type(cancel_error).__name__
                    )
            if isinstance(exc, asyncio.CancelledError):
                raise
            if isinstance(exc, TimeoutError):
                raise AnalysisExecutionError("Flower execution timed out.") from exc
            raise FlowerUnavailableError() from exc
