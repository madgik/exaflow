"""Fixed-width missingness indicators preserving their source columns."""

from copy import deepcopy

from exaflow.algorithms import specifications as specs
from exaflow.algorithms.exareme3.missing_values.missing_value_utils import (
    selected_features,
)
from exaflow.algorithms.exareme3.missing_values.missing_value_utils import (
    validate_sources,
)
from exaflow.algorithms.exareme3.utils.preprocessing_step import PreprocessingStep
from exaflow.algorithms.fedloom.feature_engineering import MissingIndicator
from exaflow.algorithms.utils.output_specifications import resolve_output_metadata


class MissingIndicatorStep(PreprocessingStep):
    @classmethod
    def get_specification(cls):
        return specs.PreprocessingStepSpecification(
            name="missing_indicator",
            label="Missing Indicator",
            desc="Create one missingness indicator per source while preserving the sources.",
            documentation=(
                "Select distinct source_variables and equally many new_column_names "
                "in matching order. Each output is numerical integer one for a "
                "missing value and zero otherwise. Numerical and categorical "
                "sources can be combined. Missing means null/None, NaN or pandas "
                "NA, not an ordinary textual category. All selected sources "
                "always produce an output, including sources without missing "
                "values during fitting. Empty participants and all-missing "
                "sources are supported. Numerical infinities are rejected. "
                "There are no fitting collectives, row drops, recipes or "
                "cross-request replay. Methodology is aligned with scikit-learn "
                "MissingIndicator(features='all')."
            ),
            enabled=True,
            parameters={
                "source_variables": specs.ParameterSpecification(
                    label="Source variables",
                    desc="Variables whose missingness is indicated.",
                    types=[specs.ParameterType.TEXT],
                    required=True,
                    multiple=True,
                    enums=specs.ParameterEnumSpecification(
                        type=specs.ParameterEnumType.INPUT_VAR_NAMES,
                        source=["variables"],
                    ),
                ),
                "new_column_names": specs.ParameterSpecification(
                    label="New column names",
                    desc="Names assigned to indicators in source order.",
                    types=[specs.ParameterType.TEXT],
                    required=True,
                    multiple=True,
                ),
            },
            outputs=specs.PreprocessingOutputsSpecification(
                new_column_names_param="new_column_names",
                columns=[
                    specs.PreprocessingOutputColumnSpecification(
                        type=specs.InputDataType.INT,
                        stattype=specs.InputDataStatType.NUMERICAL,
                        column_count_param="source_variables",
                    )
                ],
            ),
            components=[],
        )

    def validate_params(self, *, inputdata, metadata):
        validate_sources(self._params["source_variables"], metadata)

    def transform_variables(self, *, variables):
        return [*variables, *self._params["new_column_names"]]

    def transform_metadata(self, *, metadata):
        return {
            **deepcopy(metadata),
            **resolve_output_metadata(self.get_specification(), self._params, metadata),
        }

    def transform_data(self, *, data, metadata):
        sources = self._params["source_variables"]
        categorical, numerical = selected_features(sources, metadata)
        model = MissingIndicator()
        model.fit(
            agg_client=None,
            data=data,
            categorical_vars=categorical,
            numerical_vars=numerical,
        )
        values = model.transform(
            data, categorical_vars=categorical, numerical_vars=numerical
        )
        indices = {
            name: index
            for index, name in enumerate(
                model.get_feature_names_out(
                    categorical_vars=categorical, numerical_vars=numerical
                )
            )
        }
        data[self._params["new_column_names"]] = values[
            :, [indices[name] for name in sources]
        ]
        return data
