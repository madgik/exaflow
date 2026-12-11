import asyncio
from logging.config import dictConfig

from fastapi import APIRouter
from fastapi import Request
from fastapi import Response
from fastapi.responses import JSONResponse

from exaflow.controller.http.loggers import loggers
from exaflow.controller.services import analysis_service
from exaflow.controller.services import get_worker_landscape_aggregator
from exaflow.controller.services.analysis_execution import shutdown_analysis_execution
from exaflow.controller.services.analysis_execution import start_analysis_execution
from exaflow.controller.services.analysis_execution import wait_for_analysis_cleanup
from exaflow.controller.services.api.algorithm_spec_dtos import (
    AlgorithmSpecificationsDTO,
)
from exaflow.controller.services.api.algorithm_spec_dtos import (
    AnalysisInputDataSpecificationsDTO,
)
from exaflow.controller.services.api.algorithm_spec_dtos import (
    PreprocessingStepSpecificationsDTO,
)
from exaflow.controller.services.api.algorithm_spec_dtos import (
    algorithm_specifications_dtos,
)
from exaflow.controller.services.api.algorithm_spec_dtos import (
    inputdata_specification_dto,
)
from exaflow.controller.services.api.algorithm_spec_dtos import (
    preprocessing_step_specifications_dtos,
)
from exaflow.controller.services.api.analysis_request_dtos import AnalysisRequestDTO
from exaflow.controller.services.controller_shutdown import SHUTDOWN_CLEANUP_TIMEOUT
from exaflow.controller.services.controller_shutdown import SHUTDOWN_RPC_CANCEL_TIMEOUT
from exaflow.controller.services.controller_shutdown import begin_controller_shutdown
from exaflow.controller.services.startup import start_background_services
from exaflow.controller.services.startup import stop_background_services

router = APIRouter()


async def startup():
    configure_loggers()
    start_background_services()
    start_analysis_execution()


async def shutdown():
    # Uvicorn has drained the requests that could finish and cancelled the
    # others. Their analysis threads keep running until their RPCs are
    # cancelled, so cancel them here.
    begin_controller_shutdown()
    try:
        await asyncio.to_thread(stop_background_services)
    finally:
        try:
            await wait_for_analysis_cleanup(
                SHUTDOWN_RPC_CANCEL_TIMEOUT + SHUTDOWN_CLEANUP_TIMEOUT
            )
        finally:
            await asyncio.to_thread(
                shutdown_analysis_execution, SHUTDOWN_RPC_CANCEL_TIMEOUT
            )


@router.get("/datasets")
async def get_datasets():
    return get_worker_landscape_aggregator().get_all_available_datasets_per_data_model()


@router.get("/datasets_locations")
async def get_datasets_locations():
    return {
        data_model: {
            dataset: worker_id for dataset, worker_id in datasets_location.items()
        }
        for data_model, datasets_location in get_worker_landscape_aggregator()
        .get_datasets_locations()
        .datasets_locations.items()
    }


@router.get("/datasets_variables")
async def get_datasets_variables():
    return {
        data_model: {
            dataset: variables for dataset, variables in datasets_variables.items()
        }
        for data_model, datasets_variables in get_worker_landscape_aggregator()
        .get_datasets_variables()
        .datasets_variables.items()
    }


def _cdes_metadata_payload(metadata) -> dict:
    """Serialise one CDE with enumerations as an ordered code/label array.

    JSON object keys would re-stringify the integer codes on the public API,
    so the enumeration is emitted as ``[{"code": ..., "label": ...}]``,
    matching ``CDEsMetadata.json`` and preserving the declared order.
    """
    payload = metadata.model_dump()
    enumerations = payload.get("enumerations")
    if enumerations is not None:
        payload["enumerations"] = [
            {"code": code, "label": label} for code, label in enumerations.items()
        ]
    return payload


@router.get("/cdes_metadata")
async def get_cdes_metadata():
    cdes_per_data_model = get_worker_landscape_aggregator().get_cdes_per_data_model()
    return {
        data_model: {
            column: _cdes_metadata_payload(metadata)
            for column, metadata in cdes.values.items()
        }
        for data_model, cdes in cdes_per_data_model.data_models_cdes.items()
    }


@router.get("/data_models_attributes")
async def get_data_models_attributes():
    data_model_attrs = get_worker_landscape_aggregator().get_data_models_attributes()
    return {
        data_model: data_model_metadata.model_dump()
        for data_model, data_model_metadata in data_model_attrs.items()
    }


@router.get("/specifications/inputdata")
async def get_inputdata_specification() -> AnalysisInputDataSpecificationsDTO:
    return inputdata_specification_dto


@router.get("/specifications/preprocessing")
async def get_preprocessing_specifications() -> PreprocessingStepSpecificationsDTO:
    return preprocessing_step_specifications_dtos


@router.get("/specifications/algorithms")
async def get_algorithm_specifications() -> AlgorithmSpecificationsDTO:
    return algorithm_specifications_dtos


@router.post("/wla")
async def update_wla():
    await get_worker_landscape_aggregator().update_async()
    return Response()


@router.get("/healthcheck")
async def healthcheck():
    await asyncio.to_thread(get_worker_landscape_aggregator().healthcheck)
    return Response()


@router.get("/livez")
async def livez():
    # Liveness only: unlike /healthcheck, it does not depend on worker health.
    return Response()


@router.get("/healthcheck/rabbitmq")
async def rabbitmq_health(request: Request):
    consumer = getattr(request.app.state, "rabbitmq", None)
    state = (
        consumer.health()
        if consumer
        else {
            "enabled": False,
            "connected": False,
            "consuming": False,
            "active_jobs": 0,
            "last_error": None,
        }
    )
    available = not state["enabled"] or (state["connected"] and state["consuming"])
    return JSONResponse(state, status_code=200 if available else 503)


@router.post("/analysis")
async def run_analysis(analysis_request: AnalysisRequestDTO):
    # Each algorithm has its own result model, and the strategy returns it
    # already serialized, so the JSON is passed through as it is.
    return Response(
        await analysis_service.run_analysis(analysis_request),
        media_type="application/json",
    )


def configure_loggers():
    """
    The loggers should be initialized at app startup, otherwise the configs are overwritten.
    """
    dictConfig(loggers)
