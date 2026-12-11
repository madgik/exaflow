"""HTTP-independent analysis orchestration."""

from exaflow.algorithms.exareme3.utils.error_translation import translate_fedloom_error
from exaflow.algorithms.fedloom.exceptions import FedError
from exaflow.controller.services import get_worker_landscape_aggregator
from exaflow.controller.services.algorithm_execution_strategy_factory import (
    get_algorithm_execution_strategy,
)
from exaflow.controller.services.analysis_execution import analysis_slot
from exaflow.controller.services.api.algorithm_spec_dtos import specifications
from exaflow.controller.services.api.analysis_request_dtos import AnalysisRequestDTO
from exaflow.controller.services.api.analysis_request_validator import PreparedAnalysis
from exaflow.controller.services.api.analysis_request_validator import (
    validate_analysis_request,
)


def _validate(analysis_request_dto: AnalysisRequestDTO) -> PreparedAnalysis:
    try:
        return validate_analysis_request(
            analysis_request_dto=analysis_request_dto,
            algorithms_specs=specifications.enabled_algorithms,
            preprocessing_steps_specs=specifications.enabled_preprocessing_steps,
            worker_landscape_aggregator=get_worker_landscape_aggregator(),
        )
    except FedError as exc:
        raise translate_fedloom_error(exc) from exc


async def run_analysis(
    analysis_request_dto: AnalysisRequestDTO, *, wait_for_capacity: bool = False
) -> str:
    if wait_for_capacity:
        async with analysis_slot(wait_for_capacity=True):
            prepared = _validate(analysis_request_dto)
            return await get_algorithm_execution_strategy(
                analysis_request_dto, prepared=prepared
            ).execute()
    # Preserve HTTP validation and strategy creation before capacity rejection.
    prepared = _validate(analysis_request_dto)
    strategy = get_algorithm_execution_strategy(analysis_request_dto, prepared=prepared)
    async with analysis_slot():
        return await strategy.execute()
