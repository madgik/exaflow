"""Pooled imputation into source-preserving derived columns."""

from copy import deepcopy

import pandas as pd

from exaflow.algorithms import specifications as specs
from exaflow.algorithms.exareme3.missing_values.missing_value_utils import (
    approved_categories,
)
from exaflow.algorithms.exareme3.missing_values.missing_value_utils import (
    selected_features,
)
from exaflow.algorithms.exareme3.missing_values.missing_value_utils import (
    validate_distinct_sources,
)
from exaflow.algorithms.exareme3.utils.preprocessing_step import PreprocessingStep
from exaflow.algorithms.fedloom.feature_engineering import SimpleImputer
from exaflow.algorithms.utils.output_specifications import resolve_output_metadata
from exaflow.worker_communication import BadUserInput


class SimpleImputerStep(PreprocessingStep):
    @classmethod
    def get_specification(cls):
        return specs.PreprocessingStepSpecification(
            name="simple_imputer",
            label="Simple Imputer",
            desc="Create imputed columns using pooled statistics or specified constants.",
            documentation=(
                "Select distinct source_variables and equally many new_column_names "
                "in matching order. Sources and rows are retained. The strategy "
                "defaults to mean: numerical values are filled with the pooled "
                "mean. Median uses a pooled refined-histogram estimate, which can "
                "differ from linearly interpolated sample medians. Most_frequent "
                "accepts categorical sources only, using approved metadata codes "
                "and aggregated counts, never discovered categories. Ties follow "
                "metadata vocabulary order. Unknown codes or value types are "
                "rejected. Numerical mode is not supported. Constant uses "
                "fill_values per source; numerical sources default to zero and "
                "categorical sources require an explicit approved code. Mean, "
                "median and mode reject globally unobserved sources; empty local "
                "participants are allowed. Numerical outputs are real-valued; "
                "categorical outputs retain source type and enumerations. Fitted "
                "state is internal, without recipes or cross-request replay. "
                "Methodology is aligned with scikit-learn SimpleImputer, with "
                "pooled fitting and approximate medians."
            ),
            enabled=True,
            parameters={
                "source_variables": specs.ParameterSpecification(
                    label="Source variables",
                    desc="Variables whose missing values are to be filled.",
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
                    desc="Names assigned to imputed outputs in source order.",
                    types=[specs.ParameterType.TEXT],
                    required=True,
                    multiple=True,
                ),
                "strategy": specs.ParameterSpecification(
                    label="Strategy",
                    desc="Statistic or constant used to fill missing values.",
                    types=[specs.ParameterType.TEXT],
                    required=False,
                    multiple=False,
                    default="mean",
                    enums=specs.ParameterEnumSpecification(
                        type=specs.ParameterEnumType.LIST,
                        source=["mean", "median", "most_frequent", "constant"],
                    ),
                ),
                "fill_values": specs.ParameterSpecification(
                    label="Fill values",
                    desc="Replacement value for each constant-fill source.",
                    types=[specs.ParameterType.DICT],
                    required=False,
                    multiple=False,
                    dict_keys_enums=specs.ParameterEnumSpecification(
                        type=specs.ParameterEnumType.INPUT_VAR_NAMES,
                        source=["variables"],
                    ),
                ),
            },
            outputs=specs.PreprocessingOutputsSpecification(
                new_column_names_param="new_column_names",
                columns=[
                    specs.PreprocessingOutputColumnSpecification(
                        source_variables_param="source_variables",
                        numerical_type=specs.InputDataType.REAL,
                    )
                ],
            ),
            components=[specs.ComponentType.AGGREGATION_SERVER],
        )

    def validate_params(self, *, inputdata, metadata):
        sources = self._params["source_variables"]
        validate_distinct_sources(sources)
        categorical, numerical = selected_features(sources, metadata)
        strategy = self._params.get("strategy") or "mean"
        if (strategy in {"mean", "median"} and categorical) or (
            strategy == "most_frequent" and numerical
        ):
            raise BadUserInput(
                "Mean and median require numerical sources; most_frequent requires categorical sources."
            )
        fills = self._params.get("fill_values", {})
        if fills is None:
            fills = {}
        if set(fills) - set(sources) or (fills and strategy != "constant"):
            raise BadUserInput(
                "fill_values applies only to selected constant-fill sources."
            )
        categories = approved_categories(categorical, metadata)
        if strategy == "constant" and any(
            name not in fills
            or isinstance(fills[name], bool)
            or fills[name] not in values
            for name, values in categories.items()
        ):
            raise BadUserInput(
                "Provide an approved fill code for each categorical source."
            )

    def transform_variables(self, *, variables):
        return [*variables, *self._params["new_column_names"]]

    def transform_metadata(self, *, metadata):
        return {
            **deepcopy(metadata),
            **resolve_output_metadata(self.get_specification(), self._params, metadata),
        }

    def transform_data(self, *, data, metadata, agg_client=None):
        sources = self._params["source_variables"]
        categorical, numerical = selected_features(sources, metadata)
        model = SimpleImputer(
            strategy=self._params.get("strategy") or "mean",
            fill_values=self._params.get("fill_values"),
            categories=approved_categories(categorical, metadata),
        )
        model.fit(
            agg_client=agg_client,
            data=data,
            categorical_vars=categorical,
            numerical_vars=numerical,
        )
        values = pd.DataFrame(
            model.transform(
                data, categorical_vars=categorical, numerical_vars=numerical
            ),
            index=data.index,
            columns=model.get_feature_names_out(
                categorical_vars=categorical, numerical_vars=numerical
            ),
        )
        for source, name in zip(sources, self._params["new_column_names"]):
            dtype = (
                {"text": str, "int": int, "real": float}[metadata[source]["sql_type"]]
                if source in categorical
                else float
            )
            data[name] = values[source].astype(dtype)
        return data
