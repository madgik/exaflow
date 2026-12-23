"""Private controller and ServerApp HTTP endpoints."""

import asyncio
from contextlib import asynccontextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import UUID

from fastapi import FastAPI
from fastapi import Header
from fastapi import HTTPException
from fastapi import Request
from fastapi.responses import JSONResponse

from exaflower.coordinator import CoordinatorSettings
from exaflower.coordinator.cli import FlowerCLI
from exaflower.coordinator.execution import Completion
from exaflower.coordinator.execution import ExecutionError
from exaflower.coordinator.execution import ExecutionManager
from exaflower.coordinator.execution import ExecutionRequest
from exaflower.coordinator.execution import Status
from exaflower.registry import installed


def create_app(config: CoordinatorSettings, cli=None):
    manager: ExecutionManager

    @asynccontextmanager
    async def lifespan(app):
        nonlocal manager
        installed()
        with TemporaryDirectory() as home:
            manager = ExecutionManager(config, cli or FlowerCLI(Path(home), config))
            await manager.initialize()
            try:
                yield
            finally:
                await manager.shutdown()

    app = FastAPI(lifespan=lifespan)

    @app.exception_handler(ExecutionError)
    async def execution_error(request: Request, exc: ExecutionError):
        return JSONResponse(status_code=exc.status_code, content={"detail": str(exc)})

    @app.post("/runtime/reset")
    async def reset(controller_id: UUID = Header()):
        await manager.reset(controller_id)
        return {"ready": True}

    @app.get("/livez")
    async def live():
        manager.check_backend()
        return {"alive": True}

    @app.get("/readyz")
    async def ready():
        manager.check_ready()
        try:
            _, writer = await asyncio.wait_for(
                asyncio.open_connection(*config.superlink.endpoint), 2
            )
            writer.close()
            await writer.wait_closed()
        except (OSError, TimeoutError) as exc:
            raise HTTPException(503, "SuperLink unavailable") from exc
        return {"ready": True}

    @app.post("/executions/{context_id}")
    async def start(
        context_id: UUID,
        request: ExecutionRequest,
        controller_id: UUID = Header(),
        flower_attempt: UUID = Header(),
    ) -> Status:
        return manager.start(context_id, controller_id, flower_attempt, request)

    @app.get("/executions/{context_id}")
    async def status(
        context_id: UUID,
        controller_id: UUID = Header(),
        flower_attempt: UUID = Header(),
    ) -> Status:
        return manager.status(context_id, controller_id, flower_attempt)

    @app.post("/executions/{context_id}/cancel")
    async def cancel(
        context_id: UUID,
        controller_id: UUID = Header(),
        flower_attempt: UUID = Header(),
    ) -> Status:
        return manager.cancel(context_id, controller_id, flower_attempt)

    @app.post("/executions/{context_id}/completion")
    async def complete(
        context_id: UUID,
        report: Completion,
        request: Request,
        flower_attempt: UUID = Header(),
    ):
        if request.client is None or request.client.host != "127.0.0.1":
            raise HTTPException(403, "Local ServerApp only")
        manager.complete(context_id, flower_attempt, report)
        return {"received": True}

    return app
