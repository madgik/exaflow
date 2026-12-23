from abc import ABC
from ipaddress import IPv4Address
from typing import Any
from typing import Dict
from typing import List
from typing import Optional
from typing import Union
from uuid import UUID

from pydantic import AwareDatetime
from pydantic import BaseModel
from pydantic import ConfigDict
from pydantic import Field
from pydantic import field_serializer
from pydantic import field_validator

from exaflow import DType
from exaflow.algorithms.utils.inputdata_utils import Inputdata
from exaflow.column_names import DATASET_COL
from exaflow.datatypes import CATEGORICAL_STAT_TYPES
from exaflow.datatypes import StatType


class RequestIDNotFound(Exception):
    """Exception raised while checking the presence of request_id in task's arguments.

    Attributes:
        message -- explanation of the error
    """

    def __init__(self):
        self.message = "Request id is missing from task's arguments."
        super().__init__(self.message)


class DataModelUnavailable(Exception):
    """
    Exception raised when a data model is not available in the WORKER db.

    Attributes:
        worker_id -- the worker id that threw the exception
        data_model --  the unavailable data model
        message -- explanation of the error
    """

    def __init__(self, worker_id: str, data_model: str):
        self.worker_id = worker_id
        self.data_model = data_model
        self.message = f"Data model '{self.data_model}' is not available in worker: '{self.worker_id}'."


class DatasetUnavailable(Exception):
    """
    Exception raised when a dataset is not available in the WORKER db.

    Attributes:
        worker_id -- the worker id that threw the exception
        dataset --  the unavailable dataset
        message -- explanation of the error
    """

    def __init__(self, worker_id: str, dataset: str):
        self.worker_id = worker_id
        self.dataset = dataset
        self.message = (
            f"Dataset '{self.dataset}' is not available in worker: '{self.worker_id}'."
        )


class InsufficientDataError(Exception):
    def __init__(self, message):
        super().__init__(message)
        self.message = message


class BadUserInput(Exception):
    def __init__(self, message):
        super().__init__(message)
        self.message = message


class AnalysisExecutionError(Exception):
    """A recognized analysis failure with a message suitable for clients."""

    def __init__(self, message):
        super().__init__(message)
        self.message = message


# ~~~~~~~~~~~~~~~~~~~ DTOs ~~~~~~~~~~~~~~~~~~~~~~ #


class ImmutableBaseModel(BaseModel, ABC):
    model_config = ConfigDict(frozen=True)


class WorkerInfo(BaseModel):
    id: str
    ip: IPv4Address
    port: int
    data_folder: Optional[str] = None
    auto_load_data: bool = False

    @property
    def socket_addr(self) -> str:
        return f"{self.ip}:{self.port}"


class DatasetProperties(ImmutableBaseModel):
    tags: List
    properties: Dict[str, List[str]]

    @field_validator("properties")
    @classmethod
    def validate_variables(cls, properties: Dict[str, List[str]]):
        variables = properties.get("variables")
        if not isinstance(variables, list):
            raise ValueError("Dataset properties must include a 'variables' list.")
        if not all(isinstance(variable, str) for variable in variables):
            raise ValueError("Dataset variables must be strings.")
        return properties

    @property
    def variables(self) -> List[str]:
        return self.properties["variables"]


class DataModelAttributes(ImmutableBaseModel):
    tags: List
    properties: Dict


class DatasetInfo(ImmutableBaseModel):
    code: int
    label: str
    variables: List[str] = Field(default_factory=list)


class DatasetsInfoPerDataModel(ImmutableBaseModel):
    datasets_info_per_data_model: Dict[str, List[DatasetInfo]]


class CommonDataElement(ImmutableBaseModel):
    model_config = ConfigDict(frozen=True, use_enum_values=True)

    code: str
    label: str
    type: StatType
    # Categorical CDE levels always use integer codes (including derived
    # nominal columns). List-form enumerations keep integer codes natively
    # across JSON storage; dict keys are kept verbatim with no string coercion.
    enumerations: Optional[Dict[int, str]] = None
    min: Optional[float] = None
    max: Optional[float] = None

    @field_validator("enumerations", mode="before")
    @classmethod
    def _validate_enumerations(cls, enumerations):
        if enumerations is None:
            return None
        if isinstance(enumerations, list):
            validated = {}
            for item in enumerations:
                if (
                    not isinstance(item, dict)
                    or "code" not in item
                    or "label" not in item
                ):
                    raise ValueError(
                        "Enumeration entries must be mappings with 'code' and 'label'."
                    )
                code = item["code"]
                if isinstance(code, bool) or not isinstance(code, int):
                    raise ValueError("Enumeration codes must be integers.")
                validated[code] = item["label"]
        elif isinstance(enumerations, dict):
            validated = {}
            for code, label in enumerations.items():
                if isinstance(code, bool) or not isinstance(code, int):
                    raise ValueError("Enumeration codes must be integers.")
                validated[code] = label
        else:
            raise ValueError("Enumerations must be a dictionary or a code/label list.")
        return validated

    @field_serializer("enumerations", when_used="json")
    def serialize_enumerations(self, enumerations):
        # JSON object keys would stringify the declared integer codes.
        if enumerations is None:
            return None
        return [{"code": code, "label": label} for code, label in enumerations.items()]

    @property
    def is_categorical(self) -> bool:
        return self.type in CATEGORICAL_STAT_TYPES

    def _enumerations_equal(self, other: "CommonDataElement") -> bool:
        if self.enumerations == other.enumerations:
            if not self.is_categorical or self.enumerations is None:
                return True
            # Dict equality ignores key order, but the declared order defines
            # ordinal ranks and binary 0/1 coding, so only those levels must
            # be declared in the same order on every worker.
            if self.type in (StatType.ORDINAL, StatType.BINARY):
                return list(self.enumerations) == list(other.enumerations)
            return True
        return False

    def __eq__(self, other):
        return (
            isinstance(other, CommonDataElement)
            and self.code == other.code
            and self.label == other.label
            and self.type == other.type
            and self._enumerations_equal(other)
            and self.max == other.max
            and self.min == other.min
        )


class CommonDataElements(BaseModel):
    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)
    values: Dict[str, CommonDataElement]

    def __eq__(self, other):
        """
        We are overriding the equals function to check that the two cdes have identical fields except one edge case.
        The edge case is that the two comparing cdes can only contain a difference in the field of enumerations in
        the cde with code 'dataset' and still be considered compatible. A label that
        appears under different codes on the two workers is not compatible.
        """
        if set(self.values.keys()) != set(other.values.keys()):
            return False
        for cde_code in self.values.keys():
            cde1 = self.values[cde_code]
            cde2 = other.values[cde_code]
            if not cde1 == cde2 and not self._are_equal_dataset_cdes(cde1, cde2):
                return False
        return True

    def _are_equal_dataset_cdes(
        self, cde1: CommonDataElement, cde2: CommonDataElement
    ) -> bool:
        if cde1.code != DATASET_COL or cde2.code != DATASET_COL:
            return False

        if (
            cde1.label != cde2.label
            or cde1.type != cde2.type
            or cde1.max != cde2.max
            or cde1.min != cde2.min
        ):
            return False

        enumerations1 = cde1.enumerations or {}
        enumerations2 = cde2.enumerations or {}
        for code in enumerations1.keys() & enumerations2.keys():
            if enumerations1[code] != enumerations2[code]:
                return False

        # The same label under two codes makes one worker return no rows.
        label_codes = {label: code for code, label in enumerations1.items()}
        for code, label in enumerations2.items():
            other_code = label_codes.get(label)
            if other_code is not None and other_code != code:
                return False

        return True


class FlowerPreparation(BaseModel):
    """Inputs for one worker's role-specific export."""

    model_config = ConfigDict(extra="forbid")
    context_id: UUID
    inputdata: Inputdata
    algorithm: dict
    source_metadata: dict[str, CommonDataElement]
    preprocessing: list[dict[str, Any]]
    metadata: dict[str, CommonDataElement]
    expires_at: AwareDatetime

    @property
    def datasets_by_role(self) -> dict[str, list[int]]:
        roles = {}
        if self.inputdata.datasets:
            roles["training"] = self.inputdata.datasets
        if self.inputdata.validation_datasets:
            roles["validation"] = self.inputdata.validation_datasets
        return roles


class RunUdfSystemArgs(BaseModel):
    context_id: str
    inputdata: Inputdata
    metadata: Dict[str, Any]
    add_dataset_variable: bool
    preprocessing: Optional[List[Dict[str, Any]]] = None


# ~~~~~~~~~~~~~~~~~~~ Table Data DTOs ~~~~~~~~~~~~~~~~~~~~~~ #


class ColumnData(ImmutableBaseModel):
    name: str
    data: List[Any]
    type: DType

    @field_validator("type")
    @classmethod
    def validate_type(cls, tp):
        if cls.__name__ == "ColumnData":
            raise TypeError(
                "ColumnData should not be instantiated. "
                "Use ColumnDataInt, ColumnDataStr, ColumnDataFloat, ColumnDataJSON  or ColumnDataBinary instead."
            )
        column_type = cls.model_fields["type"].default
        if tp != column_type:
            raise ValueError(
                f"Objects of type {cls.__name__} have a fixed type {column_type}, "
                f"you cannot use {tp} in the constructor."
            )
        return tp


class ColumnDataInt(ColumnData):
    data: List[Union[None, int]]
    type: DType = DType.INT


class ColumnDataStr(ColumnData):
    data: List[Union[None, str]]
    type: DType = DType.STR


class ColumnDataFloat(ColumnData):
    data: List[Union[None, float]]
    type: DType = DType.FLOAT


class TabularDataResult(ImmutableBaseModel):
    title: str
    columns: List[Union[ColumnDataInt, ColumnDataStr, ColumnDataFloat]]
