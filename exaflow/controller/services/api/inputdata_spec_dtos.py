from abc import ABC
from enum import Enum
from enum import unique
from typing import List
from typing import Optional

from pydantic import BaseModel
from pydantic import ConfigDict
from pydantic import RootModel


@unique
class InputDataType(Enum):
    TEXT = "text"
    JSONOBJECT = "jsonObject"


class ImmutableBaseModel(BaseModel, ABC):
    model_config = ConfigDict(frozen=True)


class InputDataSpecificationDTO(ImmutableBaseModel):
    label: str
    desc: str
    types: List[InputDataType]
    required: bool
    min_count: Optional[int] = None
    max_count: Optional[int] = None


class AnalysisInputDataSpecificationDTO(ImmutableBaseModel):
    data_model: InputDataSpecificationDTO
    datasets: InputDataSpecificationDTO
    filters: InputDataSpecificationDTO
    variables: InputDataSpecificationDTO
    validation_datasets: Optional[InputDataSpecificationDTO] = None


class AnalysisInputDataSpecificationsDTO(RootModel[AnalysisInputDataSpecificationDTO]):
    pass


def _get_data_model_input_data_specification_dto():
    return InputDataSpecificationDTO(
        label="Data model of the data.",
        desc="The data model that the algorithm will run on.",
        types=[InputDataType.TEXT],
        required=True,
        min_count=None,
        max_count=1,
    )


def _get_validation_datasets_input_data_specification_dto(required: bool = False):
    return InputDataSpecificationDTO(
        label="Set of data to validate.",
        desc="The set of data to validate the algorithm model on.",
        types=[InputDataType.TEXT],
        required=required,
        min_count=None,
        max_count=None,
    )


def _get_datasets_input_data_specification_dto():
    return InputDataSpecificationDTO(
        label="Set of data to use.",
        desc="The set of data to run the algorithm on.",
        types=[InputDataType.TEXT],
        required=True,
        min_count=None,
        max_count=None,
    )


def _get_filters_input_data_specification_dto():
    return InputDataSpecificationDTO(
        label="Filters on the data.",
        desc="Filter rules applied before preprocessing and analysis execution.",
        types=[InputDataType.JSONOBJECT],
        required=False,
        min_count=None,
        max_count=1,
    )


def _get_variables_input_data_specification_dto():
    return InputDataSpecificationDTO(
        label="Variables.",
        desc="Source variables available to preprocessing and analysis execution.",
        types=[InputDataType.TEXT],
        required=True,
        min_count=1,
        max_count=None,
    )


def _get_analysis_inputdata_specification_dto():
    return AnalysisInputDataSpecificationsDTO(
        root=AnalysisInputDataSpecificationDTO(
            validation_datasets=_get_validation_datasets_input_data_specification_dto(),
            data_model=_get_data_model_input_data_specification_dto(),
            datasets=_get_datasets_input_data_specification_dto(),
            filters=_get_filters_input_data_specification_dto(),
            variables=_get_variables_input_data_specification_dto(),
        )
    )


inputdata_specification_dto = _get_analysis_inputdata_specification_dto()
