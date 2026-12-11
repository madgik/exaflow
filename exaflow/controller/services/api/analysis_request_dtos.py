from abc import ABC
from typing import Annotated
from typing import Any
from typing import Dict
from typing import List
from typing import Optional

from pydantic import BaseModel
from pydantic import ConfigDict
from pydantic import Field
from pydantic import StringConstraints

RequestID = Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9_-]{1,128}$")]


class ImmutableBaseModel(BaseModel, ABC):
    model_config = ConfigDict(frozen=True, extra="forbid")


class AnalysisInputDataDTO(ImmutableBaseModel):
    data_model: str
    datasets: List[str] = Field(min_length=1)
    validation_datasets: Optional[List[str]] = None
    filters: Optional[dict] = None
    variables: List[str]


PARAMETERS_TYPE = Dict[str, Any]


class AnalysisPreprocessingStepDTO(ImmutableBaseModel):
    name: str
    variables: List[str] = Field(min_length=1)
    parameters: PARAMETERS_TYPE


class AnalysisAlgorithmDTO(ImmutableBaseModel):
    name: str
    x: Optional[List[str]] = None
    y: Optional[List[str]] = None
    parameters: Optional[PARAMETERS_TYPE] = None


class AnalysisRequestDTO(BaseModel):
    model_config = ConfigDict(extra="forbid")

    request_id: Optional[RequestID] = None
    inputdata: AnalysisInputDataDTO
    preprocessing: Optional[List[AnalysisPreprocessingStepDTO]] = None
    algorithm: AnalysisAlgorithmDTO
