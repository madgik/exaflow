from abc import ABC
from typing import Any
from typing import Dict
from typing import List
from typing import Optional

from pydantic import BaseModel
from pydantic import ConfigDict
from pydantic import Field
from pydantic import RootModel

from exaflow.algorithms.specifications import AlgorithmSpecification
from exaflow.algorithms.specifications import InputDataSpecification
from exaflow.algorithms.specifications import ParameterDictValueType
from exaflow.algorithms.specifications import ParameterEnumSpecification
from exaflow.algorithms.specifications import ParameterEnumType
from exaflow.algorithms.specifications import ParameterSpecification
from exaflow.algorithms.specifications import ParameterType
from exaflow.algorithms.specifications import PreprocessingOutputColumnSpecification
from exaflow.algorithms.specifications import PreprocessingOutputsSpecification
from exaflow.algorithms.specifications import PreprocessingStepSpecification
from exaflow.controller.services.specifications import specifications
from exaflow.datatypes import StatType


class ImmutableBaseModel(BaseModel, ABC):
    model_config = ConfigDict(frozen=True)


class AlgorithmInputDataSpecificationDTO(ImmutableBaseModel):
    label: str
    desc: str
    types: List[StatType]
    required: bool
    min_count: Optional[int] = None
    max_count: Optional[int] = None


class PreprocessingVariableSpecificationDTO(ImmutableBaseModel):
    label: str
    desc: str
    types: List[StatType]
    required: bool
    min_count: Optional[int] = None
    max_count: Optional[int] = None
    requires_all: bool = False


class ParameterEnumSpecificationDTO(ImmutableBaseModel):
    type: ParameterEnumType
    source: List[Any]


class ParameterSpecificationDTO(ImmutableBaseModel):
    label: str
    desc: str
    types: List[ParameterType]
    required: bool
    multiple: bool
    default: Any = None
    enums: Optional[ParameterEnumSpecificationDTO] = None
    dict_keys_enums: Optional[ParameterEnumSpecificationDTO] = None
    dict_values_type: Optional[ParameterDictValueType] = None
    dict_values_enums: Optional[ParameterEnumSpecificationDTO] = None
    min: Optional[float] = None
    max: Optional[float] = None


class PreprocessingOutputsSpecificationDTO(ImmutableBaseModel):
    new_column_names_param: str
    columns: List[PreprocessingOutputColumnSpecification]


class PreprocessingStepSpecificationDTO(ImmutableBaseModel):
    name: str
    desc: str
    documentation: str
    label: str
    variables: PreprocessingVariableSpecificationDTO
    parameters: Optional[Dict[str, ParameterSpecificationDTO]] = None
    outputs: Optional[PreprocessingOutputsSpecificationDTO] = None
    required_preprocessing: List[str]


class AlgorithmSpecificationDTO(ImmutableBaseModel):
    name: str
    desc: str
    documentation: str
    label: str
    y: AlgorithmInputDataSpecificationDTO
    x: Optional[AlgorithmInputDataSpecificationDTO] = None
    requires_validation_datasets: bool = False
    unsupported_preprocessing: List[str] = Field(default_factory=list)
    parameters: Optional[Dict[str, ParameterSpecificationDTO]] = None
    required_preprocessing: List[str]


class AlgorithmSpecificationsDTO(RootModel[List[AlgorithmSpecificationDTO]]):
    pass


class PreprocessingStepSpecificationsDTO(
    RootModel[List[PreprocessingStepSpecificationDTO]]
):
    pass


def _convert_inputdata_specification_to_dto(self: InputDataSpecification):
    return AlgorithmInputDataSpecificationDTO(
        label=self.label,
        desc=self.desc,
        types=self.types,
        required=self.required,
        min_count=self.min_count,
        max_count=self.max_count,
    )


def _convert_parameter_enum_specification_to_dto(spec: ParameterEnumSpecification):
    return ParameterEnumSpecificationDTO(
        type=spec.type,
        source=spec.source,
    )


def _convert_parameter_specification_to_dto(spec: ParameterSpecification):
    return ParameterSpecificationDTO(
        label=spec.label,
        desc=spec.desc,
        types=spec.types,
        required=spec.required,
        multiple=spec.multiple,
        default=spec.default,
        enums=(
            _convert_parameter_enum_specification_to_dto(spec.enums)
            if spec.enums
            else None
        ),
        dict_keys_enums=(
            _convert_parameter_enum_specification_to_dto(spec.dict_keys_enums)
            if spec.dict_keys_enums
            else None
        ),
        dict_values_type=spec.dict_values_type,
        dict_values_enums=(
            _convert_parameter_enum_specification_to_dto(spec.dict_values_enums)
            if spec.dict_values_enums
            else None
        ),
        min=spec.min,
        max=spec.max,
    )


def _convert_preprocessing_outputs_specification_to_dto(
    spec: PreprocessingOutputsSpecification,
):
    return PreprocessingOutputsSpecificationDTO(
        new_column_names_param=spec.new_column_names_param,
        columns=spec.columns,
    )


def _convert_transformer_specification_to_dto(spec: PreprocessingStepSpecification):
    return PreprocessingStepSpecificationDTO(
        name=spec.name,
        desc=spec.desc,
        documentation=spec.documentation,
        label=spec.label,
        variables=PreprocessingVariableSpecificationDTO.model_validate(
            spec.variables, from_attributes=True
        ),
        parameters=(
            {
                name: _convert_parameter_specification_to_dto(value)
                for name, value in spec.parameters.items()
            }
            if spec.parameters
            else None
        ),
        outputs=(
            _convert_preprocessing_outputs_specification_to_dto(spec.outputs)
            if spec.outputs
            else None
        ),
        required_preprocessing=spec.required_preprocessing,
    )


def _convert_algorithm_specification_to_dto(
    spec: AlgorithmSpecification,
):
    return AlgorithmSpecificationDTO(
        name=spec.name,
        desc=spec.desc,
        documentation=spec.documentation,
        label=spec.label,
        y=_convert_inputdata_specification_to_dto(spec.y),
        x=_convert_inputdata_specification_to_dto(spec.x) if spec.x else None,
        requires_validation_datasets=spec.requires_validation_datasets,
        unsupported_preprocessing=spec.unsupported_preprocessing,
        parameters=(
            {
                name: _convert_parameter_specification_to_dto(value)
                for name, value in spec.parameters.items()
            }
            if spec.parameters
            else None
        ),
        required_preprocessing=spec.required_preprocessing,
    )


def _get_algorithm_specifications_dtos(
    algorithms_specs: List[AlgorithmSpecification],
) -> AlgorithmSpecificationsDTO:
    return AlgorithmSpecificationsDTO(
        root=[
            _convert_algorithm_specification_to_dto(spec) for spec in algorithms_specs
        ]
    )


def _get_preprocessing_step_specifications_dtos(
    preprocessing_steps_specs: List[PreprocessingStepSpecification],
) -> PreprocessingStepSpecificationsDTO:
    return PreprocessingStepSpecificationsDTO(
        root=[
            _convert_transformer_specification_to_dto(spec)
            for spec in preprocessing_steps_specs
        ]
    )


preprocessing_step_specifications_dtos = _get_preprocessing_step_specifications_dtos(
    list(specifications.enabled_preprocessing_steps.values()),
)


algorithm_specifications_dtos = _get_algorithm_specifications_dtos(
    list(specifications.enabled_algorithms.values()),
)
