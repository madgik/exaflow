import inspect
from abc import ABC
from abc import abstractmethod
from enum import Enum
from typing import Dict
from typing import List

import pandas as pd

from exaflow.algorithms.exareme3.utils.registry import AGGREGATION_CLIENT_PARAMETER_NAME
from exaflow.algorithms.specifications import ComponentType
from exaflow.algorithms.specifications import PreprocessingStepSpecification
from exaflow.algorithms.utils.inputdata_utils import Inputdata
from exaflow.algorithms.utils.output_specifications import resolve_output_metadata
from exaflow.algorithms.utils.output_specifications import validate_output_metadata


class PreprocessingRowEffect(Enum):
    PRESERVE = "preserve"
    FILTER = "filter"
    RESHAPE = "reshape"


class PreprocessingStep(ABC):
    row_effect = PreprocessingRowEffect.PRESERVE

    def __init__(
        self,
        *,
        variables: List[str],
        params: Dict[str, object],
    ) -> None:
        self._variables = list(variables)
        self._params = params

    @property
    def updated_variables(self) -> List[str]:
        """Selected columns whose values the step replaces."""
        return []

    @property
    def check_min_rows(self) -> bool:
        """Whether the worker should check its row count before running this step."""
        return False

    @classmethod
    @abstractmethod
    def get_specification(cls) -> PreprocessingStepSpecification:
        """Get the preprocessing step specification."""

    @classmethod
    def required_input_variables(cls) -> List[str]:
        """
        Additional variables needed from the preprocessing step
        """
        return []

    @classmethod
    def aggregation_server_required(cls) -> bool:
        return ComponentType.AGGREGATION_SERVER in cls.get_specification().components

    @abstractmethod
    def validate_params(
        self,
        *,
        inputdata: Inputdata,
        metadata: Dict[str, dict],
    ) -> None:
        """Parse and validate configured preprocessing state."""

    @abstractmethod
    def transform_variables(
        self,
        *,
        variables: List[str],
    ) -> List[str]:
        """Transform source variable names."""

    @abstractmethod
    def transform_metadata(
        self,
        *,
        metadata: Dict[str, dict],
    ) -> Dict[str, dict]:
        """Transform metadata used by local UDF execution."""

    @abstractmethod
    def transform_data(
        self,
        *,
        data: pd.DataFrame,
    ) -> pd.DataFrame:
        """Transform invocation-owned data, potentially modifying it in place.

        Callers must use the returned dataframe and cannot assume it is independent
        of the input. Copy before calling if the original data must be preserved.
        """

    def transform_data_and_metadata(
        self,
        *,
        data: pd.DataFrame,
        metadata: Dict[str, dict],
        agg_client=None,
    ) -> tuple[pd.DataFrame, Dict[str, dict]]:
        """
        Convenience wrapper for transform_data + transform_metadata.

        Preprocessing steps that declare ComponentType.AGGREGATION_SERVER can
        receive the aggregation client by using this base method and explicitly
        adding the configured aggregation client parameter to transform_data.
        """
        declared_outputs = resolve_output_metadata(
            self.get_specification(), self._params, metadata, variables=self._variables
        )
        transform_data_kwargs = {"data": data}
        transform_data_signature = inspect.signature(self.transform_data)
        if AGGREGATION_CLIENT_PARAMETER_NAME in transform_data_signature.parameters:
            transform_data_kwargs[AGGREGATION_CLIENT_PARAMETER_NAME] = agg_client
        transformed_data = self.transform_data(**transform_data_kwargs)
        transformed_metadata = self.transform_metadata(metadata=metadata)
        validate_output_metadata(
            declared_outputs, transformed_metadata, list(transformed_data.columns)
        )
        return transformed_data, transformed_metadata
