"""Source-preserving log1p_transformer preprocessing without fitting collectives."""

from copy import deepcopy

from exaflow.algorithms import specifications as specs
from exaflow.algorithms.exareme3.utils.preprocessing_step import PreprocessingStep
from exaflow.algorithms.fedloom.feature_engineering import Log1pTransformer
from exaflow.algorithms.utils.output_specifications import resolve_output_metadata
from exaflow.worker_communication import BadUserInput


class Log1pTransformerStep(PreprocessingStep):
    @classmethod
    def get_specification(cls):
        return specs.PreprocessingStepSpecification(
            name="log1p_transformer",
            required_preprocessing=["missing_values_handler"],
            label="Log1p",
            desc="Create log-one-plus columns while retaining the sources.",
            documentation=(
                "Apply log(1 + x) independently to each numerical source using a stable log1p calculation. "
                "Non-missing observations must be nonnegative. Although the mathematical function also admits -1 < x < 0, this step retains its nonnegative source contract. "
                "Infinite observations are rejected. Select distinct numerical "
                "source_variables and equally many new_column_names in source order. "
                "Original columns are retained; each output is numerical. "
                "Missing observations remain missing. Empty and all-missing inputs "
                "are supported; downstream analysis applies its own data requirements. "
                "Fitting validates local observations and records their feature schema; "
                "no statistics are estimated or aggregated. The fitted object is "
                "internal to execution, with no recipe or cross-request replay. "
                "Methodology is aligned with the corresponding NumPy transformation."
            ),
            enabled=True,
            parameters={
                "source_variables": specs.ParameterSpecification(
                    label="Source variables",
                    desc="Numerical variables to transform independently.",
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
                    desc="Names assigned to transformed outputs in source order.",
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
                        column_count_param="source_variables",
                    )
                ],
            ),
            components=[],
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

    def transform_variables(self, *, variables):
        return [*variables, *self._params["new_column_names"]]

    def transform_metadata(self, *, metadata):
        outputs = resolve_output_metadata(
            self.get_specification(), self._params, metadata
        )
        return {**deepcopy(metadata), **outputs}

    def transform_data(self, *, data):
        sources = self._params["source_variables"]
        transformer = Log1pTransformer()
        transformer.fit(
            agg_client=None,
            data=data,
            categorical_vars=[],
            numerical_vars=sources,
        )
        data[self._params["new_column_names"]] = transformer.transform(
            data, categorical_vars=[], numerical_vars=sources
        )
        return data
