import sys
import types

import pytest

from exaflow.algorithms.specifications import ComponentType

dns_module = types.ModuleType("dns")
dns_resolver_module = types.ModuleType("dns.resolver")
dns_module.resolver = dns_resolver_module
sys.modules.setdefault("dns", dns_module)
sys.modules.setdefault("dns.resolver", dns_resolver_module)

from exaflow.algorithms.utils.inputdata_utils import Inputdata
from exaflow.controller.services import algorithm_execution_strategy_factory as factory
from exaflow.controller.services.api.analysis_request_dtos import AnalysisAlgorithmDTO
from exaflow.controller.services.api.analysis_request_dtos import AnalysisInputDataDTO
from exaflow.controller.services.api.analysis_request_dtos import (
    AnalysisPreprocessingStepDTO,
)
from exaflow.controller.services.api.analysis_request_dtos import AnalysisRequestDTO
from exaflow.controller.services.api.analysis_request_validator import PreparedAnalysis
from exaflow.controller.services.exareme3.strategies import Exareme3Strategy


class _NoAggregationPreprocessing:
    @classmethod
    def aggregation_server_required(cls):
        return False


class _AggregationPreprocessing:
    @classmethod
    def aggregation_server_required(cls):
        return True


class _Specifications:
    def __init__(self, needs_aggregation=False):
        self.needs_aggregation = needs_aggregation

    def get_algorithm_type(self, algo_name):
        return factory.AlgorithmType.EXAREME3

    def get_component_types(self, algo_name):
        return [ComponentType.AGGREGATION_SERVER] if self.needs_aggregation else []


def _request(preprocessing=None):
    return AnalysisRequestDTO(
        inputdata=AnalysisInputDataDTO(
            data_model="dementia",
            datasets=["PPMI_0"],
            variables=["x"],
        ),
        preprocessing=preprocessing,
        algorithm=AnalysisAlgorithmDTO(name="sample_algo", y=["x"]),
    )


@pytest.fixture
def prepared():
    source = Inputdata(data_model="dementia", datasets=[1], variables=["x"])
    return PreparedAnalysis(source, {}, source, {})


def test_preprocessing_aggregation_requirement_contributes_component(monkeypatch):
    monkeypatch.setattr(factory, "specifications", _Specifications())
    monkeypatch.setattr(
        factory,
        "exareme3_preprocessing_step_classes",
        {
            "local": _NoAggregationPreprocessing,
            "global": _AggregationPreprocessing,
        },
    )

    components = factory._get_required_component_types(
        _request(
            preprocessing=[
                AnalysisPreprocessingStepDTO(
                    name="local", variables=["age"], parameters={}
                ),
                AnalysisPreprocessingStepDTO(
                    name="global", variables=["age"], parameters={}
                ),
            ]
        )
    )

    assert ComponentType.AGGREGATION_SERVER in components


@pytest.mark.parametrize("algorithm_needs_aggregation", [False, True])
@pytest.mark.parametrize("preprocessing_needs_aggregation", [None, False, True])
def test_factory_selects_one_strategy_with_aggregation_requirement(
    monkeypatch, prepared, algorithm_needs_aggregation, preprocessing_needs_aggregation
):
    monkeypatch.setattr(
        factory, "specifications", _Specifications(algorithm_needs_aggregation)
    )
    monkeypatch.setattr(
        factory,
        "exareme3_preprocessing_step_classes",
        {
            "local": _NoAggregationPreprocessing,
            "global": _AggregationPreprocessing,
        },
    )
    controller = types.SimpleNamespace(get_worker_tasks_handlers=lambda *args: [])
    monkeypatch.setattr(factory, "get_controller", lambda: controller)
    preprocessing = (
        [
            AnalysisPreprocessingStepDTO(
                name="global" if preprocessing_needs_aggregation else "local",
                variables=["x"],
                parameters={},
            )
        ]
        if preprocessing_needs_aggregation is not None
        else None
    )
    request = _request(preprocessing=preprocessing)

    strategy = factory.get_algorithm_execution_strategy(request, prepared=prepared)

    assert type(strategy) is Exareme3Strategy
    assert strategy._prepared is prepared
    assert strategy._needs_aggregation is (
        algorithm_needs_aggregation or bool(preprocessing_needs_aggregation)
    )


def test_factory_routes_enabled_flower_algorithm(monkeypatch, prepared):
    request = _request(preprocessing=None)
    controller = types.SimpleNamespace(get_worker_tasks_handlers=lambda *args: [])
    monkeypatch.setattr(factory, "get_controller", lambda: controller)
    monkeypatch.setitem(
        factory.specifications.enabled_algorithms,
        request.algorithm.name,
        types.SimpleNamespace(type=factory.AlgorithmType.FLOWER, components=[]),
    )
    strategy = factory.get_algorithm_execution_strategy(request, prepared=prepared)
    assert isinstance(strategy, factory.FlowerStrategy)
