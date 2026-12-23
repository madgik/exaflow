"""HTTP-independent analysis orchestration."""

from exaflow.algorithms.exareme3.utils.error_translation import translate_fedloom_error
from exaflow.algorithms.fedloom.exceptions import FedError
from exaflow.controller.services import get_worker_landscape_aggregator
from exaflow.controller.services.algorithm_execution_strategy_factory import (
    get_algorithm_execution_strategy,
)
from exaflow.controller.services.analysis_execution import track_analysis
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


async def run_analysis(analysis_request_dto: AnalysisRequestDTO) -> str:
    async with track_analysis():
        prepared = _validate(analysis_request_dto)
        strategy = get_algorithm_execution_strategy(
            analysis_request_dto, prepared=prepared
        )
        return await strategy.execute()
