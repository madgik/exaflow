"""Create min-max scaled numerical columns while retaining their sources."""

from copy import deepcopy
from math import isfinite

from exaflow.algorithms import specifications as specs
from exaflow.algorithms.exareme3.utils.preprocessing_step import PreprocessingStep
from exaflow.algorithms.fedloom.feature_engineering import MinMaxScaler
from exaflow.algorithms.utils.output_specifications import resolve_output_metadata
from exaflow.worker_communication import BadUserInput


class MinMaxScalerStep(PreprocessingStep):
    def __init__(self, *, params):
        super().__init__(params=params)
        bounds = self._params.get("feature_range")
        self._feature_range = (0.0, 1.0) if bounds is None else bounds

    @property
    def check_min_rows(self) -> bool:
        return True

    @classmethod
    def get_specification(cls):
        return specs.PreprocessingStepSpecification(
            name="minmax_scaler",
            required_preprocessing=["missing_values_handler"],
            label="Min-Max Scaler",
            desc="Create min-max scaled numerical columns while preserving the sources.",
            documentation=(
                "Scale each numerical source using its pooled minimum and maximum, "
                "computed from aggregated extrema without sharing raw data. "
                "Select distinct source_variables and equally many new_column_names "
                "in matching order. The optional feature_range contains two finite "
                "increasing bounds and defaults to [0, 1]. Constant sources map to "
                "the lower bound; only exactly zero input ranges use a unit "
                "denominator. Missing observations are ignored during fitting and "
                "remain missing. A globally unobserved source is rejected. Infinite "
                "observations are rejected; empty participants are neutral. New "
                "observations outside the fitted extrema are not clipped. Original "
                "columns are retained within the request. Fitted state is internal; "
                "no recipe or cross-request replay parameter is provided. "
                "Methodology is aligned with scikit-learn MinMaxScaler, except "
                "that nonzero near-constant ranges are not replaced with one."
            ),
            enabled=True,
            parameters={
                "source_variables": specs.ParameterSpecification(
                    label="Source variables",
                    desc="Numerical variables to scale independently.",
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
                    desc="Names assigned to the scaled outputs in source order.",
                    types=[specs.ParameterType.TEXT],
                    required=True,
                    multiple=True,
                ),
                "feature_range": specs.ParameterSpecification(
                    label="Feature range",
                    desc="Lower and upper bounds of the fitted output range.",
                    types=[specs.ParameterType.REAL],
                    required=False,
                    multiple=True,
                    default=[0.0, 1.0],
                ),
            },
            outputs=specs.PreprocessingOutputsSpecification(
                new_column_names_param="new_column_names",
                columns=[
                    specs.PreprocessingOutputColumnSpecification(
                        type=specs.InputDataType.REAL,
                        stattype=specs.InputDataStatType.NUMERICAL,
                        column_count_param="source_variables",
                    )
                ],
            ),
            components=[specs.ComponentType.AGGREGATION_SERVER],
        )

    def validate_params(self, *, inputdata, metadata):
        sources = self._params["source_variables"]
        if len(set(sources)) != len(sources):
            raise BadUserInput("Select distinct source variables.")
        for source in sources:
            source_metadata = metadata[source]
            if source_metadata.get("is_categorical") or source_metadata.get(
                "sql_type"
            ) not in {"int", "real"}:
                raise BadUserInput("Select numerical source variables.")
        bounds = self._feature_range
        if (
            len(bounds) != 2
            or not all(isfinite(value) for value in bounds)
            or bounds[0] >= bounds[1]
        ):
            raise BadUserInput(
                "feature_range must contain two finite increasing bounds."
            )

    def transform_variables(self, *, variables):
        return [*variables, *self._params["new_column_names"]]

    def transform_metadata(self, *, metadata):
        outputs = resolve_output_metadata(
            self.get_specification(), self._params, metadata
        )
        return {**deepcopy(metadata), **outputs}

    def transform_data(self, *, data, agg_client=None):
        sources = self._params["source_variables"]
        scaler = MinMaxScaler(self._feature_range)
        scaler.fit(
            agg_client=agg_client,
            data=data,
            categorical_vars=[],
            numerical_vars=sources,
        )
        data[self._params["new_column_names"]] = scaler.transform(
            data, categorical_vars=[], numerical_vars=sources
        )
        return data
