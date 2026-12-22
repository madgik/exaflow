import pandas as pd

from exaflow.algorithms import specifications as specs
from exaflow.algorithms.exareme3.feature_engineering.nominal_column_creator import (
    evaluate_filter,
)
from exaflow.algorithms.exareme3.utils.preprocessing_step import PreprocessingStep


class BinaryColumnCreator(PreprocessingStep):
    @classmethod
    def get_specification(cls) -> specs.PreprocessingStepSpecification:
        return specs.PreprocessingStepSpecification(
            name="binary_column_creator",
            required_preprocessing=["missing_values_handler"],
            label="Binary Column Creator",
            desc="Creates a binary indicator for rows matching a filter.",
            documentation=(
                "After missing-value handling, apply one filter to the selected "
                "variables. Combine conditions with AND or OR. Matching rows "
                "receive integer 1 and all other rows receive 0. Supply one unused "
                "name in new_column_names. The source columns are retained."
            ),
            enabled=True,
            variables=specs.PreprocessingVariableSpecification(
                label="Filter variables",
                desc="Variables used by the filter.",
                types=list(specs.StatType),
                required=True,
                min_count=1,
            ),
            parameters={
                "new_column_names": specs.ParameterSpecification(
                    label="New column name",
                    desc="Name assigned to the binary column.",
                    types=[specs.ParameterType.TEXT],
                    required=True,
                    multiple=True,
                ),
                "filter": specs.ParameterSpecification(
                    label="Positive filter",
                    desc="Selects the rows assigned code 1.",
                    types=[specs.ParameterType.FILTER],
                    required=True,
                    multiple=False,
                ),
            },
            outputs=specs.PreprocessingOutputsSpecification(
                new_column_names_param="new_column_names",
                columns=[
                    specs.PreprocessingOutputColumnSpecification(
                        type=specs.StatType.BINARY
                    )
                ],
            ),
        )

    def transform_data(self, *, data: pd.DataFrame) -> pd.DataFrame:
        (name,) = self.output_metadata
        data[name] = evaluate_filter(data, self._params["filter"]).astype("Int64")
        return data
