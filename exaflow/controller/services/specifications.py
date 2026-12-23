import logging
from graphlib import CycleError
from graphlib import TopologicalSorter
from itertools import chain
from typing import Dict
from typing import List
from typing import Union

from exaflow import FLOWER_ALGORITHM_FOLDERS
from exaflow import exareme3_algorithm_classes
from exaflow import exareme3_preprocessing_step_classes
from exaflow import iter_algorithm_folders
from exaflow.algorithms.specifications import AlgorithmSpecification
from exaflow.algorithms.specifications import AlgorithmType
from exaflow.algorithms.specifications import ComponentType
from exaflow.algorithms.specifications import PreprocessingStepSpecification
from exaflow.controller import config as ctrl_config
from exaflow.controller.services.flower.settings import settings as flower

logger = logging.getLogger(__name__)


class Specifications:
    SpecType = Union[AlgorithmSpecification, PreprocessingStepSpecification]
    enabled_algorithms: Dict[str, AlgorithmSpecification]
    enabled_preprocessing_steps: Dict[str, PreprocessingStepSpecification]

    def __init__(self):
        self._all_specs: Dict[str, Specifications.SpecType] = {}
        self.enabled_algorithms = {}
        self.enabled_preprocessing_steps = {}
        self._flags = {
            ComponentType.AGGREGATION_SERVER: ctrl_config.aggregation_server.enabled,
        }
        self._load_specifications()
        self._filter_specifications()
        self._validate_required_preprocessing()

    def _load_specifications(self) -> None:
        self._load_exareme3_specifications()
        if flower.enabled:
            self._load_flower_algorithm_specifications()

    def _load_flower_algorithm_specifications(self) -> None:
        seen = set()
        for folder in iter_algorithm_folders(FLOWER_ALGORITHM_FOLDERS):
            for path in sorted(folder.rglob("*.json")):
                path = path.resolve()
                if path in seen or not path.is_file():
                    continue
                seen.add(path)
                try:
                    spec = AlgorithmSpecification.model_validate_json(path.read_bytes())
                except ValueError as exc:
                    raise ValueError(
                        f"Invalid Flower specification in {path}: {exc}"
                    ) from exc
                if spec.type != AlgorithmType.FLOWER or spec.components:
                    raise ValueError(
                        f"Expected type 'flower' and no components in {path}"
                    )
                self._add_specification(spec, str(path))

    def _load_exareme3_specifications(self) -> None:
        self._load_exareme3_algorithm_specifications()
        self._load_exareme3_preprocessing_step_specifications()

    def _load_exareme3_algorithm_specifications(self) -> None:
        for algorithm_name, algorithm_cls in exareme3_algorithm_classes.items():
            spec = algorithm_cls.get_specification()
            if spec.name != algorithm_name:
                raise ValueError(
                    f"Algorithm class key '{algorithm_name}' does not match specification name '{spec.name}'."
                )
            self._add_specification(spec, f"algorithm class '{algorithm_name}'")

    def _load_exareme3_preprocessing_step_specifications(self) -> None:
        for (
            transformer_name,
            transformer_cls,
        ) in exareme3_preprocessing_step_classes.items():
            spec = transformer_cls.get_specification()
            if spec.name != transformer_name:
                raise ValueError(
                    f"Transformer class key '{transformer_name}' does not match specification name '{spec.name}'."
                )
            self._add_specification(spec, f"transformer class '{transformer_name}'")

    def _add_specification(self, spec: SpecType, source: str) -> None:
        if spec.name in self._all_specs:
            raise ValueError(f"Duplicate spec '{spec.name}' in {source}")
        self._all_specs[spec.name] = spec

    def _filter_specifications(self) -> None:
        for spec in self._all_specs.values():
            if not spec.enabled:
                continue

            if spec.components and (
                not any(self._flags.get(dt, False) for dt in spec.components)
            ):
                missing = spec.components[0].value if spec.components else "unspecified"
                logger.warning(
                    f"{type(spec).__name__} '{spec.name}' skipped: '{missing}' not deployed"
                )
                continue

            if isinstance(spec, AlgorithmSpecification):
                self.enabled_algorithms[spec.name] = spec
            else:
                self.enabled_preprocessing_steps[spec.name] = spec

    def _validate_required_preprocessing(self) -> None:
        enabled_preprocessing_steps = self.enabled_preprocessing_steps.keys()
        for spec in chain(
            self.enabled_algorithms.values(), self.enabled_preprocessing_steps.values()
        ):
            missing_required_preprocessing = sorted(
                set(spec.required_preprocessing) - enabled_preprocessing_steps
            )
            if missing_required_preprocessing:
                kind = (
                    "Algorithm"
                    if isinstance(spec, AlgorithmSpecification)
                    else "Preprocessing step"
                )
                raise ValueError(
                    f"{kind} '{spec.name}' requires preprocessing steps that are "
                    f"not enabled: {missing_required_preprocessing}."
                )

        prerequisites = {
            spec.name: spec.required_preprocessing
            for spec in self.enabled_preprocessing_steps.values()
        }
        try:
            TopologicalSorter(prerequisites).prepare()
        except CycleError as exc:
            cycle = " -> ".join(exc.args[1])
            raise ValueError(
                f"Preprocessing prerequisites form a cycle: {cycle}."
            ) from exc

    def get_algorithm_type(self, algo_name: str) -> AlgorithmType:
        if algo_name not in self.enabled_algorithms:
            raise KeyError(f"Algorithm '{algo_name}' not enabled or not found.")
        return self.enabled_algorithms[algo_name].type

    def get_component_types(self, algo_name: str) -> List[ComponentType]:
        if algo_name not in self.enabled_algorithms:
            raise KeyError(f"Algorithm '{algo_name}' not enabled or not found.")
        return self.enabled_algorithms[algo_name].components


specifications = Specifications()
