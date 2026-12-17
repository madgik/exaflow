"""Derive median/IQR-scaled columns while retaining their sources."""

from exaflow.algorithms import specifications as specs
from exaflow.algorithms.exareme3.utils.preprocessing_step import PreprocessingStep
from exaflow.algorithms.fedloom.feature_engineering import RobustScaler


class RobustScalerStep(PreprocessingStep):
    @property
    def check_min_rows(self) -> bool:
        return True

    @classmethod
    def get_specification(cls):
        return specs.PreprocessingStepSpecification(
            name="robust_scaler",
            required_preprocessing=["missing_values_handler"],
            label="Robust Scaler",
            desc="Create median/IQR-scaled numerical columns while preserving the sources.",
            documentation=(
                "Subtract the pooled median and divide by the pooled interquartile "
                "range (75th minus 25th percentile). Quartiles are estimated using "
                "iteratively refined histograms without exchanging raw observations; "
                "they need not equal linearly interpolated sample quantiles. "
                "Select distinct numerical variables and supply equally many "
                "new_column_names in matching order. Each source is fitted "
                "independently. Exactly zero IQR uses scale one; outputs are not "
                "clipped. Configure the earlier missing-values step to handle "
                "missing values in the selected sources. Globally unobserved "
                "sources and infinite inputs are rejected. "
                "Original columns are retained within the request. Fitted state "
                "is internal; no recipe or cross-request replay parameter is "
                "provided. Methodology is aligned with scikit-learn RobustScaler, "
                "with approximate quartiles and a zero-only scale fallback."
            ),
            enabled=True,
            variables=specs.PreprocessingVariableSpecification(
                label="Source variables",
                desc="Numerical variables to scale using median and IQR.",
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

    def transform_data(self, *, data, agg_client=None):
        sources = self._variables
        names = list(self.output_metadata)
        scaler = RobustScaler()
        scaler.fit(
            agg_client=agg_client,
            data=data,
            categorical_vars=[],
            numerical_vars=sources,
        )
        data[names] = scaler.transform(
            data, categorical_vars=[], numerical_vars=sources
        )
        return data
