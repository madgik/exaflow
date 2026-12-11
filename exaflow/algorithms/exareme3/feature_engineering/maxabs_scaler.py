"""Create max-absolute scaled columns while retaining their sources."""

from copy import deepcopy

from exaflow.algorithms import specifications as specs
from exaflow.algorithms.exareme3.utils.preprocessing_step import PreprocessingStep
from exaflow.algorithms.fedloom.feature_engineering import MaxAbsScaler
from exaflow.algorithms.utils.output_specifications import resolve_output_metadata


class MaxAbsScalerStep(PreprocessingStep):
    @property
    def check_min_rows(self) -> bool:
        return True

    @classmethod
    def get_specification(cls):
        return specs.PreprocessingStepSpecification(
            name="maxabs_scaler",
            required_preprocessing=["missing_values_handler"],
            label="Max-Abs Scaler",
            desc="Create max-absolute scaled numerical columns while preserving the sources.",
            documentation=(
                "Divide each numerical source by its pooled maximum absolute "
                "observation, computed from aggregated extrema without sharing raw "
                "data. Select distinct numerical variables and equally many "
                "new_column_names in matching order. Exactly zero maxima use one; "
                "nonzero tiny maxima are retained. The transformation does not center "
                "the values. Missing observations are ignored during fitting and "
                "remain missing. Globally unobserved sources and infinite "
                "observations are rejected. Empty participants contribute neutral "
                "extrema. New values outside the fitted maximum are not clipped. "
                "Original columns are retained within the request. Fitted state is "
                "internal; no recipe or cross-request replay parameter is provided. "
                "Methodology is aligned with scikit-learn MaxAbsScaler, except "
                "that nonzero near-zero scales are not replaced with one."
            ),
            enabled=True,
            variables=specs.InputDataSpecification(
                label="Source variables",
                desc="Numerical variables to scale independently.",
                types=[specs.InputDataType.INT, specs.InputDataType.REAL],
                stattypes=[specs.InputDataStatType.NUMERICAL],
                required=True,
                min_count=1,
            ),
            parameters={
                "new_column_names": specs.ParameterSpecification(
                    label="New column names",
                    desc="Names assigned to the scaled outputs in source order.",
                    types=[specs.ParameterType.TEXT],
                    required=True,
                    multiple=True,
                ),
            },
            outputs=specs.PreprocessingOutputsSpecification(
                new_column_names_param="new_column_names",
                columns=[
                    specs.PreprocessingOutputColumnSpecification(
                        type=specs.InputDataType.REAL,
                        stattype=specs.InputDataStatType.NUMERICAL,
                        column_count_from_variables=True,
                    )
                ],
            ),
            components=[specs.ComponentType.AGGREGATION_SERVER],
        )

    def transform_variables(self, *, variables):
        return [*variables, *self._params["new_column_names"]]

    def transform_metadata(self, *, metadata):
        outputs = resolve_output_metadata(
            self.get_specification(), self._params, metadata, variables=self._variables
        )
        return {**deepcopy(metadata), **outputs}

    def transform_data(self, *, data, agg_client=None):
        sources = self._variables
        scaler = MaxAbsScaler()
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
