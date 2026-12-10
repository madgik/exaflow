from enum import Enum
from enum import unique
from typing import Any
from typing import Dict
from typing import List
from typing import Optional

from pydantic import BaseModel
from pydantic import ConfigDict
from pydantic import Field
from pydantic import model_validator

from exaflow.datatypes import CATEGORICAL_CDE_TYPES
from exaflow.datatypes import CDEType


@unique
class AlgorithmType(Enum):
    EXAREME3 = "exareme3"


@unique
class PreprocessingStepType(Enum):
    EXAREME3_PREPROCESSING_STEP = "exareme3_preprocessing_step"


@unique
class InputDataType(Enum):
    REAL = "real"
    INT = "int"
    TEXT = "text"
    JSONOBJECT = "jsonObject"


@unique
class InputDataStatType(Enum):
    """Statistical type an input slot accepts.

    Slots match CDEs one-to-one: a ``continuous``/``discrete`` CDE only satisfies
    ``NUMERICAL``, a ``nominal`` CDE only ``NOMINAL``, an ``ordinal`` CDE only
    ``ORDINAL`` and a ``binary`` CDE only ``BINARY``. A slot that accepts several
    categorical kinds has to list each of them.
    """

    NUMERICAL = "numerical"
    NOMINAL = "nominal"
    ORDINAL = "ordinal"
    BINARY = "binary"


# For slots that take any categorical variable, e.g. covariates that are dummy
# coded or grouping variables. Slots that require binary or ordinal semantics
# must NOT use this and list BINARY or ORDINAL alone.
CATEGORICAL_STATTYPES = (
    InputDataStatType.NOMINAL,
    InputDataStatType.ORDINAL,
    InputDataStatType.BINARY,
)

STATTYPE_PER_CDE_TYPE = {
    CDEType.CONTINUOUS: InputDataStatType.NUMERICAL,
    CDEType.DISCRETE: InputDataStatType.NUMERICAL,
    CDEType.NOMINAL: InputDataStatType.NOMINAL,
    CDEType.ORDINAL: InputDataStatType.ORDINAL,
    CDEType.BINARY: InputDataStatType.BINARY,
}


@unique
class ParameterType(str, Enum):
    REAL = "real"
    INT = "int"
    TEXT = "text"
    BOOLEAN = "boolean"
    DICT = "dict"


@unique
class ParameterDictValueType(str, Enum):
    REAL = "real"
    INT = "int"
    TEXT = "text"
    BOOLEAN = "boolean"
    FILTER = "filter"


@unique
class PreprocessingOutputEnumerationSource(str, Enum):
    DICT_KEYS = "dict_keys"
    PREFIXED_RANGE = "prefixed_range"


@unique
class ParameterEnumType(str, Enum):
    LIST = "list"
    INPUT_VAR_CDE_ENUMS = "input_var_CDE_enums"
    FIXED_VAR_CDE_ENUMS = "fixed_var_CDE_enums"
    INPUT_VAR_NAMES = "input_var_names"


@unique
class PreprocessingStepName(str, Enum):
    CATEGORICAL_COLUMN_CREATOR = "categorical_column_creator"
    KMEANS_COLUMN_CREATOR = "kmeans_cluster_creator"
    LONGITUDINAL_TRANSFORMER = "longitudinal_transformer"
    MISSING_VALUES_HANDLER = "missing_values_handler"
    OUTLIER_WINSORIZER = "outlier_winsorizer"

    def __str__(self) -> str:
        return str.__str__(self)


@unique
class AlgorithmName(str, Enum):
    ANOVA_ONEWAY = "anova_oneway"
    ANOVA_TWOWAY = "anova_twoway"
    BINNED_MANN_WHITNEY_U_TEST = "binned_mann_whitney_u_test"
    COX_REGRESSION_CLASSICAL = "cox_regression_classical"
    DESCRIBE = "describe"
    KMEANS = "kmeans"
    LINEAR_REGRESSION = "linear_regression"
    LINEAR_REGRESSION_CV = "linear_regression_cv"
    LOGISTIC_REGRESSION = "logistic_regression"
    LOGISTIC_REGRESSION_CV = "logistic_regression_cv"
    LMM = "lmm"
    GLMM_BINARY = "glmm_binary"
    GLMM_ORDINAL = "glmm_ordinal"
    HISTOGRAM = "histogram"
    NAIVE_BAYES_GAUSSIAN = "naive_bayes_gaussian"
    NAIVE_BAYES_CATEGORICAL = "naive_bayes_categorical"
    NAIVE_BAYES_CATEGORICAL_CV = "naive_bayes_categorical_cv"
    NAIVE_BAYES_GAUSSIAN_CV = "naive_bayes_gaussian_cv"
    PCA = "pca"
    PEARSON_CORRELATION = "pearson_correlation"
    LINEAR_SVM = "linear_svm"
    TTEST_INDEPENDENT = "ttest_independent"
    TTEST_ONESAMPLE = "ttest_onesample"
    TTEST_PAIRED = "ttest_paired"
    COX_REGRESSION_STACKED = "cox_regression_stacked"
    OUTLIER_REPORT = "outlier_report"
    STANDARDIZED_MEAN_DIFFERENCE = "standardized_mean_difference"

    def __str__(self) -> str:
        return str.__str__(self)


@unique
class ComponentType(str, Enum):
    AGGREGATION_SERVER = "AGGREGATION_SERVER"


class ImmutableBaseModel(BaseModel):
    model_config = ConfigDict(frozen=True)


class InputDataSpecification(ImmutableBaseModel):
    label: str
    desc: str
    types: List[InputDataStatType]
    required: bool
    min_count: Optional[int] = None
    max_count: Optional[int] = None

    @model_validator(mode="after")
    def validate_count_bounds(self):
        if self.min_count is not None and self.min_count < 0:
            raise ValueError(
                f"In inputdata '{self.label}', 'min_count' should be greater than or equal to 0."
            )
        if self.max_count is not None and self.max_count < 0:
            raise ValueError(
                f"In inputdata '{self.label}', 'max_count' should be greater than or equal to 0."
            )
        if (
            self.min_count is not None
            and self.max_count is not None
            and self.min_count > self.max_count
        ):
            raise ValueError(
                f"In inputdata '{self.label}', 'min_count' cannot be greater than 'max_count'."
            )
        return self


class ParameterEnumSpecification(ImmutableBaseModel):
    type: ParameterEnumType
    source: List[str]


class ParameterSpecification(ImmutableBaseModel):
    label: str
    desc: str
    types: List[ParameterType]
    required: bool
    multiple: bool
    default: Any = None
    enums: Optional[ParameterEnumSpecification] = None
    dict_keys_enums: Optional[ParameterEnumSpecification] = None
    dict_values_type: Optional[ParameterDictValueType] = None
    dict_values_enums: Optional[ParameterEnumSpecification] = None
    min: Optional[float] = None
    max: Optional[float] = None
    # Only for parameters that select an input variable (INPUT_VAR_NAMES enums):
    # the selected variable must match one of these types exactly.
    variable_types: Optional[List[InputDataStatType]] = None

    @model_validator(mode="after")
    def validate_variable_types(self):
        if self.variable_types is not None and (
            self.enums is None or self.enums.type != ParameterEnumType.INPUT_VAR_NAMES
        ):
            raise ValueError(
                f"In parameter '{self.label}', 'variable_types' requires "
                "enums of type 'input_var_names'."
            )
        return self


class PreprocessingOutputEnumerationsSpecification(ImmutableBaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    source_parameter_name: str = Field(min_length=1)
    source_type: PreprocessingOutputEnumerationSource
    additional_value_parameter_name: Optional[str] = Field(default=None, min_length=1)
    prefix_parameter_name: Optional[str] = Field(default=None, min_length=1)

    @model_validator(mode="after")
    def validate_source_fields(self):
        if self.source_type == PreprocessingOutputEnumerationSource.DICT_KEYS:
            if self.prefix_parameter_name is not None:
                raise ValueError("dict_keys does not support prefix_parameter_name.")
        elif (
            not self.prefix_parameter_name
            or self.additional_value_parameter_name is not None
        ):
            raise ValueError(
                "prefixed_range requires prefix_parameter_name and does not support "
                "additional_value_parameter_name."
            )
        return self


class PreprocessingOutputColumnSpecification(ImmutableBaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    type: CDEType
    column_count_param: Optional[str] = Field(default=None, min_length=1, pattern=r"\S")
    enumerations: Optional[PreprocessingOutputEnumerationsSpecification] = None

    @model_validator(mode="after")
    def validate_column_type(self):
        categorical = self.type in CATEGORICAL_CDE_TYPES
        if categorical != (self.enumerations is not None):
            raise ValueError("Only categorical outputs require enumerations.")
        return self


class PreprocessingOutputsSpecification(ImmutableBaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    new_column_names_param: str = Field(min_length=1)
    columns: List[PreprocessingOutputColumnSpecification] = Field(min_length=1)


class WorkflowStepSpecification(ImmutableBaseModel):
    name: str
    desc: str
    documentation: str
    label: str
    enabled: bool
    parameters: Optional[Dict[str, ParameterSpecification]] = None
    components: List[ComponentType] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_parameters(self):
        if not self.parameters:
            return self

        cls_values = {
            "label": self.label,
            "x": getattr(self, "x", None),
            "y": getattr(self, "y", None),
        }
        for param_value in self.parameters.values():
            _validate_parameter_enums(param_value, cls_values)
            _validate_parameter_type_dict(param_value, cls_values)
            _validate_parameter_type_dict_enums(param_value, cls_values)
        return self


class AlgorithmSpecification(WorkflowStepSpecification):
    y: InputDataSpecification
    x: Optional[InputDataSpecification] = None
    requires_validation_datasets: bool = False
    type: AlgorithmType = AlgorithmType.EXAREME3
    required_preprocessing: List[str] = Field(default_factory=list)


class PreprocessingStepSpecification(WorkflowStepSpecification):
    model_config = ConfigDict(frozen=True, extra="forbid")

    outputs: Optional[PreprocessingOutputsSpecification] = None
    type: PreprocessingStepType = PreprocessingStepType.EXAREME3_PREPROCESSING_STEP

    @model_validator(mode="after")
    def validate_output_parameters(self):
        if self.outputs is None:
            return self

        def require_parameter(name, expected_type, *, multiple=False, required=True):
            parameter = (self.parameters or {}).get(name)
            if (
                parameter is None
                or parameter.types != [expected_type]
                or parameter.multiple != multiple
                or (required and not parameter.required)
            ):
                raise ValueError(f"Invalid output parameter specification: '{name}'.")

        require_parameter(
            self.outputs.new_column_names_param, ParameterType.TEXT, multiple=True
        )
        for column in self.outputs.columns:
            if column.column_count_param is not None:
                parameter = (self.parameters or {}).get(column.column_count_param)
                if parameter is None or not parameter.required:
                    raise ValueError(
                        f"Invalid output parameter specification: '{column.column_count_param}'."
                    )
                if not parameter.multiple:
                    require_parameter(column.column_count_param, ParameterType.INT)
            enums = column.enumerations
            if enums is None:
                continue
            dictionary = (
                enums.source_type == PreprocessingOutputEnumerationSource.DICT_KEYS
            )
            require_parameter(
                enums.source_parameter_name,
                ParameterType.DICT if dictionary else ParameterType.INT,
            )
            if enums.prefix_parameter_name is not None:
                require_parameter(enums.prefix_parameter_name, ParameterType.TEXT)
            if enums.additional_value_parameter_name is not None:
                require_parameter(
                    enums.additional_value_parameter_name,
                    ParameterType.TEXT,
                    required=False,
                )
        return self


def _validate_parameter_with_enums_type_fixed_var_CDE_enums(param_value, cls_values):
    if len(param_value.enums.source) != 1:
        raise ValueError(
            f"In algorithm '{cls_values['label']}', parameter '{param_value.label}' has enums type 'fixed_var_CDE_enums' "
            f"that supports only one value. Value given: {param_value.enums.source}."
        )


def _validate_parameter_with_enums_type_input_var_CDE_enums(param_value, cls_values):
    if len(param_value.enums.source) != 1:
        raise ValueError(
            f"In algorithm '{cls_values['label']}', parameter '{param_value.label}' has enums type 'input_var_CDE_enums' "
            f"that supports only one value. Value given: {param_value.enums.source}."
        )

    value = param_value.enums.source[0]  # Only one value is allowed
    if value not in ["x", "y"]:
        raise ValueError(
            f"In algorithm '{cls_values['label']}', parameter '{param_value.label}' has enums type 'input_var_CDE_enums' "
            f"that supports only 'x' or 'y' as source. Value given: '{value}'."
        )
    if param_value.multiple:
        raise ValueError(
            f"In algorithm '{cls_values['label']}', parameter '{param_value.label}' has enums type 'input_var_CDE_enums' "
            f"that doesn't support 'multiple=True', in the parameter."
        )
    variable_spec = cls_values["x"] if value == "x" else cls_values["y"]
    if variable_spec is None:
        raise ValueError(
            f"In algorithm '{cls_values['label']}', parameter '{param_value.label}' has enums type "
            f"'{ParameterEnumType.INPUT_VAR_CDE_ENUMS.value}' with source '{value}', but the algorithm "
            f"does not define that variable specification."
        )
    if variable_spec.max_count is None or variable_spec.max_count > 1:
        raise ValueError(
            f"In algorithm '{cls_values['label']}', parameter '{param_value.label}' has enums type "
            f"'{ParameterEnumType.INPUT_VAR_CDE_ENUMS.value}' "
            f"that requires max_count=1 in its linked variable specification '{variable_spec.label}'."
        )


def _validate_parameter_with_enums_type_input_var_names(param_value, cls_values):
    if param_value.types != [ParameterType.TEXT]:
        raise ValueError(
            f"In algorithm '{cls_values['label']}', parameter '{param_value.label}' has enums type "
            f"'{ParameterEnumType.INPUT_VAR_NAMES.value}' that supports ONLY 'types=[\"text\"]' but the 'types' "
            f"provided were {[t.value for t in param_value.types]}."
        )
    _validate_input_var_names_enum_sources(
        parameter_label=param_value.label,
        enum_spec=param_value.enums,
        cls_values=cls_values,
    )


def _validate_input_var_names_enum_sources(
    *,
    parameter_label: str,
    enum_spec: ParameterEnumSpecification,
    cls_values,
):
    has_algorithm_input_specs = (
        cls_values.get("x") is not None or cls_values.get("y") is not None
    )
    allowed_sources = {"x", "y"} if has_algorithm_input_specs else {"variables"}
    invalid_sources = [
        source for source in enum_spec.source if source not in allowed_sources
    ]
    if invalid_sources:
        raise ValueError(
            f"In algorithm '{cls_values['label']}', parameter '{parameter_label}' has enums type "
            f"'{ParameterEnumType.INPUT_VAR_NAMES.value}' with unsupported sources {invalid_sources}. "
            f"Allowed sources are {sorted(allowed_sources)}."
        )


def _validate_parameter_enums(param_value, cls_values):
    if not param_value.enums:
        return
    if param_value.enums.type == ParameterEnumType.FIXED_VAR_CDE_ENUMS:
        _validate_parameter_with_enums_type_fixed_var_CDE_enums(param_value, cls_values)
    elif param_value.enums.type == ParameterEnumType.INPUT_VAR_CDE_ENUMS:
        _validate_parameter_with_enums_type_input_var_CDE_enums(param_value, cls_values)
    elif param_value.enums.type == ParameterEnumType.INPUT_VAR_NAMES:
        _validate_parameter_with_enums_type_input_var_names(param_value, cls_values)


def _validate_parameter_type_dict(param_value, cls_values):
    if ParameterType.DICT in param_value.types:
        if len(param_value.types) > 1:
            raise ValueError(
                f"In algorithm '{cls_values['label']}', parameter '{param_value.label}' cannot use 'dict' type "
                f"combined with other types. Types provided: {param_value.types}. "
            )


def _validate_parameter_type_dict_keys_enums(param_value, cls_values):
    if not param_value.dict_keys_enums:
        return

    if ParameterType.DICT not in param_value.types:
        raise ValueError(
            f"In algorithm '{cls_values['label']}', parameter '{param_value.label}' has the property 'dict_keys_enums' "
            f"but the allowed 'types' is not '{ParameterType.DICT}'."
        )
    if param_value.dict_keys_enums.type == ParameterEnumType.INPUT_VAR_NAMES:
        _validate_input_var_names_enum_sources(
            parameter_label=param_value.label,
            enum_spec=param_value.dict_keys_enums,
            cls_values=cls_values,
        )


def _validate_parameter_type_dict_values_enums(param_value, cls_values):
    if not param_value.dict_values_enums:
        return

    if ParameterType.DICT not in param_value.types:
        raise ValueError(
            f"In algorithm '{cls_values['label']}', parameter '{param_value.label}' has the property 'dict_values_enums' "
            f"but the allowed 'types' is not '{ParameterType.DICT}'."
        )


def _validate_parameter_type_dict_values_type(param_value, cls_values):
    if not param_value.dict_values_type:
        return

    if ParameterType.DICT not in param_value.types:
        raise ValueError(
            f"In algorithm '{cls_values['label']}', parameter '{param_value.label}' has the property 'dict_values_type' "
            f"but the allowed 'types' is not '{ParameterType.DICT}'."
        )


def _validate_parameter_type_dict_enums_not_allowed(param_value, cls_values):
    if not param_value.enums:
        return

    if ParameterType.DICT in param_value.types:
        raise ValueError(
            f"In algorithm '{cls_values['label']}', parameter '{param_value.label}' has the property 'enums' "
            f"but since the 'types' is '{ParameterType.DICT}', you should use 'dict_keys_enums' and 'dict_values_enums'."
        )


def _validate_parameter_type_dict_enums(param_value, cls_values):
    _validate_parameter_type_dict_keys_enums(param_value, cls_values)
    _validate_parameter_type_dict_values_type(param_value, cls_values)
    _validate_parameter_type_dict_values_enums(param_value, cls_values)
    _validate_parameter_type_dict_enums_not_allowed(param_value, cls_values)
