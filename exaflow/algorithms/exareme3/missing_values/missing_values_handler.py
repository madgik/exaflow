from __future__ import annotations

from enum import Enum
from typing import Any
from typing import Dict
from typing import List

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer

from exaflow.algorithms import specifications as specs
from exaflow.algorithms.exareme3.utils.metadata import (
    promote_discrete_variables_to_continuous,
)
from exaflow.algorithms.exareme3.utils.preprocessing_step import PreprocessingStep
from exaflow.algorithms.utils.inputdata_utils import Inputdata
from exaflow.datatypes import CATEGORICAL_CDE_TYPES
from exaflow.worker_communication import BadUserInput
from exaflow.worker_communication import InsufficientDataError


class MissingValueStrategy(str, Enum):
    DROP = "drop"
    MEAN = "mean"
    MEDIAN = "median"
    MOST_FREQUENT = "most_frequent"
    CONSTANT = "constant"


class MissingValuesHandler(PreprocessingStep):
    """Preprocessing step for handling missing values."""

    def __init__(
        self,
        *,
        params: Dict[str, object],
    ):
        super().__init__(params=params)

        raw_strategies = self._params.get("strategies") or {}
        self._strategies: Dict[str, str] = {
            str(var): str(value) for var, value in raw_strategies.items()
        }

        raw_fill_values = self._params.get("fill_values") or {}
        self._fill_values: Dict[str, object] = {
            str(var): value for var, value in raw_fill_values.items()
        }

    @classmethod
    def get_specification(cls) -> specs.PreprocessingStepSpecification:
        allowed_values = [strategy.value for strategy in MissingValueStrategy]
        return specs.PreprocessingStepSpecification(
            name="missing_values_handler",
            desc="Handle missing values per selected variable strategy.",
            documentation=(
                "Handle missing values using a selected strategy for each "
                "variable.\n\n"
                "Configure one missing-value strategy per variable with "
                "'strategies':\n"
                "  - 'drop' removes rows with missing values for the variable.\n"
                "  - 'mean' fills missing numerical values with the mean computed "
                "from each worker's local dataset, not the global mean.\n"
                "  - 'median' fills missing numerical values with the median computed "
                "from each worker's local dataset, not the global median.\n"
                "  - 'most_frequent' fills missing values with the most frequent "
                "value computed from each worker's local dataset, not the global "
                "mode.\n"
                "  - 'constant' fills missing values with the value from 'fill_values'.\n\n"
                "The optional 'fill_values' setting provides scalar replacement "
                "values for variables using the 'constant' strategy."
            ),
            label="Missing Values Handler",
            enabled=True,
            parameters={
                "strategies": specs.ParameterSpecification(
                    label="Strategies",
                    desc="Per-variable missing values handling strategy.",
                    types=[specs.ParameterType.DICT],
                    required=True,
                    multiple=False,
                    dict_keys_enums=specs.ParameterEnumSpecification(
                        type=specs.ParameterEnumType.INPUT_VAR_NAMES,
                        source=["variables"],
                    ),
                    dict_values_enums=specs.ParameterEnumSpecification(
                        type=specs.ParameterEnumType.LIST,
                        source=allowed_values,
                    ),
                ),
                "fill_values": specs.ParameterSpecification(
                    label="Fill Values",
                    desc="Replacement value for each constant-fill variable.",
                    types=[specs.ParameterType.DICT],
                    required=False,
                    multiple=False,
                    dict_keys_enums=specs.ParameterEnumSpecification(
                        type=specs.ParameterEnumType.INPUT_VAR_NAMES,
                        source=["variables"],
                    ),
                ),
            },
            type=specs.PreprocessingStepType.EXAREME3_PREPROCESSING_STEP,
            components=[],
        )

    def validate_params(
        self,
        *,
        inputdata: Inputdata,
        metadata: Dict[str, dict],
    ) -> None:
        allowed_values = {strategy.value for strategy in MissingValueStrategy}
        invalid_values = {
            var: strategy
            for var, strategy in self._strategies.items()
            if strategy not in allowed_values
        }
        if invalid_values:
            raise BadUserInput(
                "Invalid per-variable strategy values provided: "
                f"{invalid_values}. Allowed values are: {sorted(allowed_values)}."
            )

        requested_vars = set(inputdata.variables)
        unknown_vars = sorted(set(self._strategies) - requested_vars)
        if unknown_vars:
            raise BadUserInput(
                "Per-variable strategies include variables not present in inputdata.variables: "
                f"{unknown_vars}."
            )

        unknown_fill_value_vars = sorted(set(self._fill_values) - set(self._strategies))
        if unknown_fill_value_vars:
            raise BadUserInput(
                "'fill_values' can only be provided for variables declared in "
                f"'strategies'. Unknown variables: {unknown_fill_value_vars}."
            )

        for var, strategy in self._strategies.items():
            if var not in metadata:
                raise BadUserInput(f"Variable '{var}' is missing from metadata.")
            if (
                strategy
                in (
                    MissingValueStrategy.MEAN.value,
                    MissingValueStrategy.MEDIAN.value,
                )
                and metadata.get(var, {}).get("type") in CATEGORICAL_CDE_TYPES
            ):
                raise BadUserInput(
                    f"Strategy '{strategy}' can only be used for numerical variables. "
                    f"Variable '{var}' is categorical."
                )

        for var, fill_value in self._fill_values.items():
            if self._strategies[var] != MissingValueStrategy.CONSTANT.value:
                raise BadUserInput(
                    f"'fill_values[{var}]' can only be provided when strategy is "
                    f"'{MissingValueStrategy.CONSTANT.value}'."
                )
            if not _is_supported_fill_value(fill_value):
                raise BadUserInput(
                    f"'fill_values[{var}]' should be a scalar "
                    "(text/int/real/boolean/null)."
                )

        self._validate_categorical_constant_fill_values(metadata=metadata)

    def transform_variables(
        self,
        *,
        variables: List[str],
    ) -> List[str]:
        return list(variables)

    def transform_metadata(
        self,
        *,
        metadata: Dict[str, dict],
    ) -> Dict[str, dict]:
        return promote_discrete_variables_to_continuous(
            metadata=metadata,
            variables=self._variables_promoted_to_continuous(),
        )

    def transform_data(
        self,
        *,
        data: pd.DataFrame,
    ) -> pd.DataFrame:
        return self._apply_column_strategies(
            data=data,
            strategies=self._strategies,
            fill_values=self._fill_values,
        )

    def transform_data_and_metadata(
        self,
        *,
        data: pd.DataFrame,
        metadata: Dict[str, dict],
        agg_client=None,
    ) -> tuple[pd.DataFrame, Dict[str, dict]]:
        # Enforce categorical constant-fill constraints at runtime too.
        self._validate_categorical_constant_fill_values(metadata=metadata)
        return self.transform_data(data=data), self.transform_metadata(
            metadata=metadata
        )

    def _apply_column_strategies(
        self,
        *,
        data: pd.DataFrame,
        strategies: Dict[str, str],
        fill_values: Dict[str, object],
    ) -> pd.DataFrame:
        if not strategies:
            return data

        missing_columns = sorted(set(strategies) - set(data.columns))
        if missing_columns:
            raise BadUserInput(
                "Variables declared in missing-values preprocessing were not found in "
                f"the runtime data: {missing_columns}."
            )

        # Align missing value representation so None/pd.NA are treated consistently.
        transformed = data.where(pd.notna(data), np.nan)

        drop_columns = [
            column
            for column, strategy in strategies.items()
            if strategy == MissingValueStrategy.DROP.value
        ]
        if drop_columns:
            transformed = transformed.dropna(axis=0, how="any", subset=drop_columns)

        if transformed.empty:
            return transformed

        for column, strategy in strategies.items():
            if strategy == MissingValueStrategy.DROP.value:
                continue

            if (
                strategy
                in {
                    MissingValueStrategy.MEAN.value,
                    MissingValueStrategy.MEDIAN.value,
                    MissingValueStrategy.MOST_FREQUENT.value,
                }
                and transformed[column].isna().all()
            ):
                raise InsufficientDataError(
                    "Insufficient data: variable "
                    f"'{column}' has only missing values on this worker, "
                    f"cannot apply '{strategy}' imputation."
                )

            imputer_kwargs: Dict[str, Any] = {
                "strategy": strategy,
                "keep_empty_features": True,
            }
            if (
                strategy == MissingValueStrategy.CONSTANT.value
                and column in fill_values
            ):
                imputer_kwargs["fill_value"] = fill_values[column]

            column_dtype = transformed[column].dtype
            try:
                imputer = SimpleImputer(**imputer_kwargs)
                imputed = imputer.fit_transform(transformed[[column]]).reshape(-1)
                transformed[column] = _restore_imputed_values(
                    imputed=imputed,
                    index=transformed.index,
                    original_dtype=column_dtype,
                    strategy=strategy,
                    fill_value=imputer_kwargs.get("fill_value"),
                )
            except (TypeError, ValueError, OverflowError) as exc:
                raise BadUserInput(
                    "Could not apply missing values strategy "
                    f"'{strategy}' for variable '{column}': {exc}"
                ) from exc

        return transformed

    def _variables_promoted_to_continuous(self) -> List[str]:
        promoted_variables = []
        for variable, strategy in self._strategies.items():
            if strategy in (
                MissingValueStrategy.MEAN.value,
                MissingValueStrategy.MEDIAN.value,
            ):
                promoted_variables.append(variable)
            elif strategy == MissingValueStrategy.CONSTANT.value and isinstance(
                self._fill_values.get(variable), float
            ):
                promoted_variables.append(variable)
        return promoted_variables

    def _validate_categorical_constant_fill_values(
        self,
        *,
        metadata: Dict[str, dict],
    ) -> None:
        for var, strategy in self._strategies.items():
            if (
                strategy == MissingValueStrategy.CONSTANT.value
                and metadata.get(var, {}).get("type") in CATEGORICAL_CDE_TYPES
                and var not in self._fill_values
            ):
                raise BadUserInput(
                    f"Categorical variable '{var}' with strategy "
                    f"'{MissingValueStrategy.CONSTANT.value}' requires "
                    f"'fill_values[{var}]' to be one of the variable enum codes."
                )

        for var, fill_value in self._fill_values.items():
            if metadata.get(var, {}).get("type") not in CATEGORICAL_CDE_TYPES:
                continue
            allowed_enum_codes = _get_allowed_categorical_codes(metadata, var)
            if not (
                isinstance(fill_value, (int, str)) and not isinstance(fill_value, bool)
            ):
                raise BadUserInput(
                    f"'fill_values[{var}]' should be an integer or text "
                    "categorical enum code."
                )
            # Enum codes are native: integer CDE codes and text codes of
            # derived categoricals. Fill values are compared without string
            # coercion so integer codes never match text enum keys.
            if fill_value not in allowed_enum_codes:
                raise BadUserInput(
                    f"'fill_values[{var}]' should be one of the variable "
                    f"categorical enum codes: "
                    f"{sorted(allowed_enum_codes, key=str)}."
                )


def _is_supported_fill_value(value: object) -> bool:
    return isinstance(value, (str, int, float, bool)) or value is None


def _restore_imputed_values(
    *,
    imputed: np.ndarray,
    index: pd.Index,
    original_dtype: Any,
    strategy: str,
    fill_value: object,
) -> pd.Series:
    """Restore integer codes that SimpleImputer widened to float.

    SimpleImputer converts nullable integer columns to float64. Strategies
    that keep integer codes intact (constant fills with an integer code, and
    most-frequent imputation on integer columns) cast the imputed values back
    to the original integer dtype so CDE codes stay integers.
    """
    keeps_integer_codes = strategy == MissingValueStrategy.MOST_FREQUENT.value or (
        strategy == MissingValueStrategy.CONSTANT.value
        and (
            fill_value is None
            or (isinstance(fill_value, int) and not isinstance(fill_value, bool))
        )
    )
    if keeps_integer_codes and pd.api.types.is_integer_dtype(original_dtype):
        return pd.Series(imputed, index=index).astype(original_dtype)
    return pd.Series(imputed, index=index)


def _get_allowed_categorical_codes(
    metadata: Dict[str, dict],
    variable: str,
) -> set:
    # Enum keys stay native: integer CDE codes and text codes of derived
    # categoricals. Never stringify so fill values are compared as typed.
    enums = metadata.get(variable, {}).get("enumerations") or {}
    if isinstance(enums, dict):
        return set(enums.keys())
    return set(enums)
