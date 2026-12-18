from __future__ import annotations

from typing import Any
from typing import Dict
from typing import List

import pandas as pd

from exaflow.algorithms import specifications as specs
from exaflow.algorithms.exareme3.utils.preprocessing_step import PreprocessingStep
from exaflow.algorithms.utils.inputdata_utils import Inputdata
from exaflow.worker_communication import BadUserInput
from exaflow.datatypes import StatType
from exaflow.worker_communication import BadUserInput


class NominalColumnCreator(PreprocessingStep):
    def __init__(
        self,
        *,
        variables: List[str],
        params: Dict[str, object],
    ):
        super().__init__(variables=variables, params=params)
        self._code = next(iter(self.output_metadata))
        enumerations = self.output_metadata[self._code]["enumerations"]
        self._label_to_code = {label: code for code, label in enumerations.items()}
        rules = self._params.get("rules", {})
        self._rules: Dict[str, dict] = dict(rules) if isinstance(rules, dict) else {}
        default_enumeration = self._params.get("default_enumeration")
        if default_enumeration is None or not str(default_enumeration).strip():
            raise BadUserInput("Enumeration values must be nonblank.")
        self._default_enumeration = str(default_enumeration)

    @classmethod
    def get_specification(cls) -> specs.PreprocessingStepSpecification:
        return specs.PreprocessingStepSpecification(
            name="nominal_column_creator",
            required_preprocessing=["missing_values_handler"],
            desc="Creates a new nominal column based on filter rules.",
            documentation=(
                "Creates an integer-coded nominal variable by evaluating filter "
                "rules against the requested source variables. Each rule key "
                "becomes an enumeration label coded 1..K in declaration order. "
                "Rows matching exactly one rule receive that code; rows matching "
                "none receive the default enumeration code. Rows matching "
                "multiple rules are rejected. "
                "Supply one name in new_column_names for the created column."
            ),
            label="Nominal Column Creator",
            enabled=True,
            variables=specs.PreprocessingVariableSpecification(
                label="Rule variables",
                desc="Variables used by the category rules.",
                types=[
                    specs.StatType.CONTINUOUS,
                    specs.StatType.DISCRETE,
                    specs.StatType.NOMINAL,
                    specs.StatType.ORDINAL,
                    specs.StatType.BINARY,
                ],
                required=True,
                min_count=1,
            ),
            parameters={
                "new_column_names": specs.ParameterSpecification(
                    label="New column names",
                    desc="Names assigned to the new nominal columns.",
                    types=[specs.ParameterType.TEXT],
                    required=True,
                    multiple=True,
                ),
                "rules": specs.ParameterSpecification(
                    label="Enumeration filters",
                    desc="Dictionary where each key is an enumeration value and each value is a filter that creates it.",
                    types=[specs.ParameterType.DICT],
                    required=True,
                    multiple=False,
                    dict_values_type=specs.ParameterDictValueType.FILTER,
                ),
                "default_enumeration": specs.ParameterSpecification(
                    label="Default enumeration",
                    desc="Enumeration assigned when no rule matches.",
                    types=[specs.ParameterType.TEXT],
                    required=True,
                    multiple=False,
                ),
            },
            outputs=specs.PreprocessingOutputsSpecification(
                new_column_names_param="new_column_names",
                columns=[
                    specs.PreprocessingOutputColumnSpecification(
                        type=StatType.NOMINAL,
                        enumerations=specs.PreprocessingOutputEnumerationsSpecification(
                            source_parameter_name="rules",
                            source_type=specs.PreprocessingOutputEnumerationSource.DICT_KEYS,
                            additional_value_parameter_name="default_enumeration",
                        ),
                    )
                ],
            ),
            type=specs.PreprocessingStepType.EXAREME3_PREPROCESSING_STEP,
            components=[],
        )

    def validate_params(
        self,
        *,
        inputdata: Inputdata,
        metadata: Dict[str, dict],
    ) -> None:
        if self._code in metadata:
            raise BadUserInput(
                f"Preprocessing step 'nominal_column_creator' cannot create variable '{self._code}' because it already exists."
            )
        if not self._rules:
            raise BadUserInput("'rules' parameter should not be blank.")
        invalid_enumerations = [
            key for key in self._rules.keys() if not isinstance(key, str) or not key
        ]
        if invalid_enumerations:
            raise BadUserInput(
                f"Rule enumeration values should be non-empty strings: {invalid_enumerations}."
            )

    def transform_data(
        self,
        *,
        data: pd.DataFrame,
    ) -> pd.DataFrame:
        match_count = pd.Series(0, index=data.index)
        default_code = (
            self._label_to_code[self._default_enumeration]
            if self._default_enumeration is not None
            else pd.NA
        )
        output = pd.Series(
            [default_code] * len(data),
            index=data.index,
            dtype="Int64",
        )

        for enumeration, filter_ in self._rules.items():
            mask = _evaluate_filter(data, filter_).fillna(False)
            match_count = match_count + mask.astype(int)
            output.loc[mask] = self._label_to_code[enumeration]

        if (match_count > 1).any():
            raise BadUserInput("Rows matched multiple nominal_column_creator rules.")

        data[self._code] = output
        return data


def _evaluate_filter(data: pd.DataFrame, filter_: dict) -> pd.Series:
    if "condition" in filter_:
        condition = filter_["condition"]
        rules = filter_.get("rules", [])
        if condition == "AND":
            mask = pd.Series(True, index=data.index)
            for rule in rules:
                mask = mask & _evaluate_filter(data, rule)
            return mask
        if condition == "OR":
            mask = pd.Series(False, index=data.index)
            for rule in rules:
                mask = mask | _evaluate_filter(data, rule)
            return mask
        raise BadUserInput(f"Condition: {condition} is not acceptable.")

    if "id" not in filter_:
        raise BadUserInput(
            "Invalid filters format. Filters did not contain the keys: 'condition' or 'id'."
        )

    column = filter_["id"]
    if column not in data.columns:
        raise BadUserInput(f"Column '{column}' does not exist in the input data.")

    return _evaluate_filter_rule(data[column], filter_)


def _evaluate_filter_rule(series: pd.Series, rule: Dict[str, Any]) -> pd.Series:
    operator = rule["operator"]
    value = rule.get("value")

    if operator == "equal":
        mask = series == value
    elif operator == "not_equal":
        mask = (series != value) & series.notna()
    elif operator == "less":
        mask = series < value
    elif operator == "greater":
        mask = series > value
    elif operator == "less_or_equal":
        mask = series <= value
    elif operator == "greater_or_equal":
        mask = series >= value
    elif operator == "between":
        mask = series.between(value[0], value[1])
    elif operator == "not_between":
        mask = ~series.between(value[0], value[1]) & series.notna()
    elif operator == "is_null":
        mask = series.isnull()
    elif operator == "is_not_null":
        mask = series.notnull()
    elif operator == "in":
        mask = series.isin(value)
    elif operator == "not_in":
        mask = ~series.isin(value) & series.notna()
    else:
        raise BadUserInput(f"Operator: {operator} is not acceptable.")

    return mask.fillna(False).astype(bool)
