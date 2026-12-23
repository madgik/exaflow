from typing import List

from exaflow import exareme3_preprocessing_step_classes
from exaflow.algorithms.specifications import AlgorithmType
from exaflow.algorithms.specifications import ComponentType
from exaflow.controller.services.api.analysis_request_dtos import AnalysisRequestDTO
from exaflow.controller.services.api.analysis_request_validator import PreparedAnalysis
from exaflow.controller.services.controller import get_controller
from exaflow.controller.services.exareme3.strategies import Exareme3Strategy
from exaflow.controller.services.flower.strategy import FlowerStrategy
from exaflow.controller.services.specifications import specifications
from exaflow.controller.services.strategy_interface import AlgorithmExecutionStrategyI
from exaflow.controller.uid_generator import UIDGenerator


def get_algorithm_execution_strategy(
    analysis_request_dto: AnalysisRequestDTO,
    *,
    prepared: PreparedAnalysis,
) -> AlgorithmExecutionStrategyI:
    if not analysis_request_dto.request_id:
        analysis_request_dto.request_id = UIDGenerator().get_a_uid()

    algorithm_name = analysis_request_dto.algorithm.name
    algo_type = specifications.get_algorithm_type(algorithm_name)
    needs_aggregation = (
        ComponentType.AGGREGATION_SERVER
        in _get_required_component_types(analysis_request_dto)
    )
    strategy = FlowerStrategy if algo_type == AlgorithmType.FLOWER else Exareme3Strategy
    return strategy(
        get_controller(),
        analysis_request_dto,
        prepared=prepared,
        needs_aggregation=needs_aggregation,
    )


def _get_required_component_types(
    analysis_request_dto: AnalysisRequestDTO,
) -> List[ComponentType]:
    algorithm_name = analysis_request_dto.algorithm.name
    components = list(specifications.get_component_types(algorithm_name))
    for preprocessing_step in analysis_request_dto.preprocessing or []:
        preprocessing_step_cls = exareme3_preprocessing_step_classes[
            preprocessing_step.name
        ]
        if preprocessing_step_cls.aggregation_server_required():
            components.append(ComponentType.AGGREGATION_SERVER)
    return components
