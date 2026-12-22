import asyncio

import pytest
from fastapi import FastAPI
from pydantic import ValidationError

import exaflow.controller.services.api.analysis_request_validator as analysis_request_validator
from exaflow import exareme3_algorithm_classes
from exaflow.algorithms.exareme3.cluster.kmeans_cluster_creator import (
    KMeansClusterCreator,
)
from exaflow.algorithms.exareme3.feature_engineering.binary_column_creator import (
    BinaryColumnCreator,
)
from exaflow.algorithms.exareme3.feature_engineering.nominal_column_creator import (
    NominalColumnCreator,
)
from exaflow.algorithms.exareme3.longitudinal.longitudinal_transformer import (
    LongitudinalTransformer,
)
from exaflow.algorithms.exareme3.missing_values.missing_values_handler import (
    MissingValuesHandler,
)
from exaflow.algorithms.exareme3.outliers.outlier_report import OutlierReport
from exaflow.algorithms.exareme3.outliers.outlier_winsorizer import OutlierWinsorizer
from exaflow.algorithms.specifications import AlgorithmSpecification
from exaflow.algorithms.specifications import InputDataSpecification
from exaflow.algorithms.specifications import ParameterDictValueType
from exaflow.algorithms.specifications import ParameterEnumSpecification
from exaflow.algorithms.specifications import ParameterEnumType
from exaflow.algorithms.specifications import ParameterSpecification
from exaflow.algorithms.specifications import ParameterType
from exaflow.algorithms.specifications import StatType
from exaflow.controller.http.error_handlers import register_error_handlers
from exaflow.controller.services.api.analysis_request_dtos import AnalysisAlgorithmDTO
from exaflow.controller.services.api.analysis_request_dtos import AnalysisInputDataDTO
from exaflow.controller.services.api.analysis_request_dtos import (
    AnalysisPreprocessingStepDTO,
)
from exaflow.controller.services.api.analysis_request_dtos import AnalysisRequestDTO
from exaflow.data_filters import FilterError
from exaflow.worker_communication import BadUserInput
from exaflow.worker_communication import CommonDataElement
from tests.standalone_tests.controller.asgi_client import controller_client

DATA_MODEL = "dementia:0.1"
SOURCE_VARIABLES = ("age", "gender", "diagnosis", "outcome")


class FakeWorkerLandscapeAggregator:
    def get_all_available_datasets_per_data_model(self):
        return {DATA_MODEL: ["dataset_a", "validation_a"]}

    def get_cdes(self, data_model):
        return _cdes()


def _cde(code, cde_type, *, enumerations=None):
    return CommonDataElement(
        code=code,
        label=code,
        type=cde_type,
        enumerations=enumerations,
    )


def _cdes():
    return {
        "age": _cde("age", "discrete"),
        "weight": _cde("weight", "continuous"),
        "gender": _cde(
            "gender",
            "nominal",
            enumerations={1: "M", 2: "F"},
        ),
        "diagnosis": _cde(
            "diagnosis",
            "nominal",
            enumerations={1: "AD", 2: "CN"},
        ),
        "outcome": _cde(
            "outcome",
            "nominal",
            enumerations={1: "yes", 2: "no"},
        ),
        "visitid": _cde(
            "visitid",
            "ordinal",
            enumerations={0: "BL", 1: "FL1"},
        ),
        "stage": _cde("stage", "ordinal", enumerations={0: "I", 1: "II"}),
        "smoker": _cde("smoker", "binary", enumerations={0: "n", 1: "y"}),
        "event": _cde("event", "binary", enumerations={0: "absent", 1: "present"}),
        "notes": _cde("notes", "nominal"),
        "dataset": _cde(
            "dataset", "nominal", enumerations={1: "dataset_a", 2: "validation_a"}
        ),
    }


def _algorithm_spec(
    parameters=None,
    *,
    requires_validation_datasets=False,
    y_types=(StatType.NOMINAL,),
    x_types=(StatType.NOMINAL,),
):
    return AlgorithmSpecification(
        name="sample_algorithm",
        desc="sample",
        documentation="sample",
        label="Sample Algorithm",
        enabled=True,
        requires_validation_datasets=requires_validation_datasets,
        y=InputDataSpecification(
            label="Outcome",
            desc="Outcome variable.",
            types=list(y_types),
            required=True,
            min_count=1,
            max_count=1,
        ),
        x=InputDataSpecification(
            label="Features",
            desc="Feature variables.",
            types=list(x_types),
            required=True,
            min_count=1,
        ),
        parameters=parameters,
    )


def _request(
    *,
    data_model=DATA_MODEL,
    datasets=None,
    validation_datasets=None,
    preprocessing=None,
    x=None,
    y=None,
    variables=None,
    parameters=None,
):
    return AnalysisRequestDTO(
        inputdata=AnalysisInputDataDTO(
            data_model=data_model,
            datasets=["dataset_a"] if datasets is None else datasets,
            validation_datasets=validation_datasets,
            variables=variables or list(SOURCE_VARIABLES),
        ),
        preprocessing=preprocessing,
        algorithm=AnalysisAlgorithmDTO(
            name="sample_algorithm",
            x=x or ["gender"],
            y=y or ["outcome"],
            parameters={} if parameters is None else parameters,
        ),
    )


def _default_preprocessing_specs():
    return {
        "binary_column_creator": BinaryColumnCreator.get_specification(),
        "nominal_column_creator": NominalColumnCreator.get_specification(),
        "longitudinal_transformer": LongitudinalTransformer.get_specification(),
        "missing_values_handler": MissingValuesHandler.get_specification(),
    }


def _validate(request, *, algorithms_specs=None, preprocessing_steps_specs=None):
    return analysis_request_validator.validate_analysis_request(
        analysis_request_dto=request,
        algorithms_specs=algorithms_specs or {"sample_algorithm": _algorithm_spec()},
        preprocessing_steps_specs=preprocessing_steps_specs
        or _default_preprocessing_specs(),
        worker_landscape_aggregator=FakeWorkerLandscapeAggregator(),
    )


def _validate_parameter_request(parameters, parameter_specs):
    return _validate(
        _request(parameters=parameters),
        algorithms_specs={
            "sample_algorithm": _algorithm_spec(parameters=parameter_specs)
        },
    )


def _post_parameter_request(parameters, parameter_specs):
    app = FastAPI()
    register_error_handlers(app)
    algorithms_specs = {"sample_algorithm": _algorithm_spec(parameters=parameter_specs)}
    body = _request(parameters=parameters).model_dump(mode="json")

    @app.post("/analysis")
    async def run_analysis(analysis_request_dto: AnalysisRequestDTO):
        analysis_request_validator.validate_analysis_request(
            analysis_request_dto=analysis_request_dto,
            algorithms_specs=algorithms_specs,
            preprocessing_steps_specs=_default_preprocessing_specs(),
            worker_landscape_aggregator=FakeWorkerLandscapeAggregator(),
        )
        return "ok"

    async def _call():
        async with controller_client(app) as client:
            response = await client.post("/analysis", json=body)
            body_text = response.text
            return response.status_code, body_text

    return asyncio.run(_call())


def _missing_values_step(variables=SOURCE_VARIABLES):
    return AnalysisPreprocessingStepDTO(
        name="missing_values_handler",
        variables=list(variables),
        parameters={"strategies": {variable: "drop" for variable in variables}},
    )


def _risk_group_step(rules=None, *, variables=None):
    return AnalysisPreprocessingStepDTO(
        name="nominal_column_creator",
        variables=["age", "diagnosis"] if variables is None else variables,
        parameters={
            "new_column_names": ["risk_group"],
            "rules": rules
            or {
                "high": {
                    "condition": "AND",
                    "rules": [
                        {
                            "id": "age",
                            "operator": "greater_or_equal",
                            "value": 80,
                        }
                    ],
                },
                "medium": {
                    "condition": "AND",
                    "rules": [
                        {
                            "id": "diagnosis",
                            "operator": "equal",
                            "value": 1,
                        }
                    ],
                },
            },
            "default_enumeration": "low",
        },
    )


def test_valid_analysis_request_uses_inputdata_variables_and_algorithm_xy():
    _validate(_request())


def test_missing_values_handler_covers_columns_outside_algorithm_inputs():
    request = _request(
        variables=["age", "gender", "outcome"],
        preprocessing=[_missing_values_step(("gender", "outcome"))],
    )

    with pytest.raises(BadUserInput, match="requires all workflow variables.*age"):
        _validate(request)


@pytest.mark.parametrize("includes_output", [False, True])
def test_missing_values_handler_covers_earlier_outputs(includes_output):
    variables = (
        [*SOURCE_VARIABLES, "risk_group"] if includes_output else SOURCE_VARIABLES
    )
    request = _request(
        x=["risk_group"],
        preprocessing=[
            _missing_values_step(),
            _risk_group_step(),
            _missing_values_step(variables),
        ],
    )

    if includes_output:
        _validate(request)
    else:
        with pytest.raises(
            BadUserInput, match="requires all workflow variables.*risk_group"
        ):
            _validate(request)


def _validate_types(*, x, y, x_types=None, y_types=None):
    spec = _algorithm_spec(
        x_types=x_types or (StatType.NOMINAL,),
        y_types=y_types or (StatType.NOMINAL,),
    )
    return _validate(
        _request(x=x, y=y, variables=x + y),
        algorithms_specs={"sample_algorithm": spec},
    )


ANY_CATEGORICAL = (
    StatType.NOMINAL,
    StatType.ORDINAL,
    StatType.BINARY,
)


def test_slot_accepting_all_categorical_types_accepts_each_categorical_cde():
    _validate_types(
        x=["stage", "gender"],
        y=["smoker"],
        x_types=ANY_CATEGORICAL,
        y_types=ANY_CATEGORICAL,
    )


@pytest.mark.parametrize("cde", ["stage", "smoker"])
def test_nominal_slot_rejects_ordinal_and_binary_cdes(cde):
    with pytest.raises(BadUserInput, match=f"'{cde}'.*only \\['nominal'\\]"):
        _validate_types(x=["gender"], y=[cde])


@pytest.mark.parametrize("cde", ["gender", "stage"])
def test_binary_slot_rejects_non_binary_categorical_cdes(cde):
    with pytest.raises(BadUserInput, match=f"'{cde}'.*only \\['binary'\\]"):
        _validate_types(
            x=["age"],
            y=[cde],
            x_types=(StatType.CONTINUOUS, StatType.DISCRETE),
            y_types=(StatType.BINARY,),
        )


def test_binary_slot_accepts_binary_cde():
    _validate_types(
        x=["age"],
        y=["smoker"],
        x_types=(StatType.CONTINUOUS, StatType.DISCRETE),
        y_types=(StatType.BINARY,),
    )


def test_two_level_nominal_cde_is_not_accepted_as_binary():
    # `gender` has exactly two levels but is declared nominal.
    with pytest.raises(BadUserInput, match="'gender'.*has type 'nominal'"):
        _validate_types(
            x=["age"],
            y=["gender"],
            x_types=(StatType.CONTINUOUS, StatType.DISCRETE),
            y_types=(StatType.BINARY,),
        )


@pytest.mark.parametrize("cde", ["gender", "smoker", "diagnosis"])
def test_ordinal_slot_rejects_non_ordinal_categorical_cdes(cde):
    with pytest.raises(BadUserInput, match=f"'{cde}'.*only \\['ordinal'\\]"):
        _validate_types(
            x=["age"],
            y=[cde],
            x_types=(StatType.CONTINUOUS, StatType.DISCRETE),
            y_types=(StatType.ORDINAL,),
        )


def test_ordinal_slot_accepts_ordinal_cde():
    _validate_types(
        x=["age"],
        y=["stage"],
        x_types=(StatType.CONTINUOUS, StatType.DISCRETE),
        y_types=(StatType.ORDINAL,),
    )


@pytest.mark.parametrize("cde", ["stage", "smoker", "gender"])
def test_numerical_slot_rejects_every_categorical_cde(cde):
    with pytest.raises(BadUserInput, match=f"'{cde}'.*should NOT be categorical"):
        _validate_types(
            x=["age"],
            y=[cde],
            x_types=(StatType.CONTINUOUS, StatType.DISCRETE),
            y_types=(StatType.CONTINUOUS, StatType.DISCRETE),
        )


def test_binary_slot_rejects_numerical_cde():
    with pytest.raises(BadUserInput, match="'age'.*should be categorical"):
        _validate_types(
            x=["stage"],
            y=["age"],
            y_types=(StatType.BINARY,),
            x_types=ANY_CATEGORICAL,
        )


def _event_var_spec(types):
    return {
        "event_var": ParameterSpecification(
            label="Event variable",
            desc="Event variable.",
            types=types,
            required=True,
            multiple=False,
            enums=ParameterEnumSpecification(
                type=ParameterEnumType.INPUT_VAR_NAMES,
                source=["x"],
            ),
        )
    }


def test_input_var_names_selector_uses_text_parameter_type():
    spec = _algorithm_spec(
        _event_var_spec([ParameterType.TEXT]),
        y_types=(StatType.CONTINUOUS, StatType.DISCRETE),
        x_types=ANY_CATEGORICAL,
    )
    _validate(
        _request(
            x=["smoker", "gender"],
            y=["age"],
            variables=["smoker", "gender", "age"],
            parameters={"event_var": "smoker"},
        ),
        algorithms_specs={"sample_algorithm": spec},
    )


def test_scalar_parameter_rejects_stat_types():
    with pytest.raises(ValidationError):
        ParameterSpecification(
            label="Param",
            desc="Param.",
            types=[StatType.BINARY],
            required=True,
            multiple=False,
        )


def test_rejects_categorical_cde_without_enumerations():
    with pytest.raises(BadUserInput, match="without enumerations"):
        _validate(_request(y=["notes"], variables=["gender", "notes"]))


def test_old_inputdata_xy_shape_fails_dto_validation():
    with pytest.raises(ValidationError):
        AnalysisRequestDTO.model_validate(
            {
                "inputdata": {
                    "data_model": DATA_MODEL,
                    "datasets": ["dataset_a"],
                    "x": ["gender"],
                    "y": ["outcome"],
                    "variables": ["gender", "outcome"],
                },
                "algorithm": {
                    "name": "sample_algorithm",
                    "x": ["gender"],
                    "y": ["outcome"],
                },
            }
        )


def test_top_level_parameters_shape_fails_dto_validation():
    with pytest.raises(ValidationError):
        AnalysisRequestDTO.model_validate(
            {
                "inputdata": {
                    "data_model": DATA_MODEL,
                    "datasets": ["dataset_a"],
                    "variables": ["gender", "outcome"],
                },
                "parameters": {},
                "algorithm": {
                    "name": "sample_algorithm",
                    "x": ["gender"],
                    "y": ["outcome"],
                },
            }
        )


def test_dict_preprocessing_shape_fails_dto_validation():
    with pytest.raises(ValidationError):
        AnalysisRequestDTO.model_validate(
            {
                "inputdata": {
                    "data_model": DATA_MODEL,
                    "datasets": ["dataset_a"],
                    "variables": ["gender", "outcome"],
                },
                "preprocessing": {"nominal_column_creator": {}},
                "algorithm": {
                    "name": "sample_algorithm",
                    "x": ["gender"],
                    "y": ["outcome"],
                },
            }
        )


def test_dict_parameter_with_filter_values_is_validated():
    parameter = ParameterSpecification(
        label="Enumeration filters",
        desc="Dictionary where each value is a filter.",
        types=[ParameterType.DICT],
        required=True,
        multiple=False,
        dict_values_type=ParameterDictValueType.FILTER,
    )

    analysis_request_validator._validate_parameters(
        parameters={
            "rules": {
                "high": {
                    "condition": "AND",
                    "rules": [{"id": "age", "operator": "greater", "value": 70}],
                }
            }
        },
        parameters_specs={"rules": parameter},
        inputdata=analysis_request_validator._build_source_inputdata(
            _request(), _cdes()
        ),
        data_model_cdes=_cdes(),
    )


def test_rejects_rules_dict_value_that_is_not_a_filter():
    with pytest.raises(FilterError, match="Filter type can only be dict"):
        steps = [_missing_values_step(), _risk_group_step(rules={"high": "bad"})]
        _validate(_request(preprocessing=steps))


def test_derived_categorical_cde_is_available_to_algorithm_x():
    steps = [_missing_values_step(), _risk_group_step()]
    _validate(_request(preprocessing=steps, x=["risk_group", "gender"]))


def test_derived_categorical_cde_contains_rule_and_default_enumerations():
    prepared = analysis_request_validator._validate_and_apply_preprocessing(
        analysis_request_dto=_request(
            preprocessing=[_missing_values_step(), _risk_group_step()]
        ),
        preprocessing_steps_specs=_default_preprocessing_specs(),
        data_model_cdes=_cdes(),
    )
    transformed_inputdata = prepared.transformed_inputdata
    transformed_cdes = prepared.transformed_cdes

    assert "risk_group" in transformed_inputdata.variables
    assert transformed_cdes["risk_group"].model_dump() == {
        "code": "risk_group",
        "label": "risk_group",
        "type": "nominal",
        "enumerations": {1: "high", 2: "medium", 3: "low"},
        "min": None,
        "max": None,
    }


@pytest.mark.parametrize(
    "default",
    [
        {},
        {"default_enumeration": None},
        {"default_enumeration": ""},
        {"default_enumeration": " \t"},
        {"default_enumeration": 1},
    ],
    ids=["omitted", "null", "empty", "whitespace", "non-string"],
)
def test_categorical_creator_requires_a_nonblank_text_default(default):
    step = _risk_group_step()
    step.parameters.pop("default_enumeration")
    step.parameters.update(default)

    with pytest.raises(BadUserInput, match="Default enumeration"):
        _validate(_request(preprocessing=[_missing_values_step(), step]))


def test_rejects_algorithm_x_unknown_after_preprocessing():
    with pytest.raises(BadUserInput, match="does not exist in the data model"):
        _validate(_request(x=["unknown"]))


def test_outlier_report_rejects_categorical_variables():
    spec = OutlierReport.get_specification()
    request = _request(
        x=["gender"],
        y=["age"],
        parameters={"strategies": {"gender": "iqr"}},
        preprocessing=[_missing_values_step()],
    )
    request.algorithm = request.algorithm.model_copy(update={"name": spec.name})

    with pytest.raises(
        BadUserInput, match="gender.*Additional variables.*should NOT be categorical"
    ):
        _validate(request, algorithms_specs={spec.name: spec})


@pytest.mark.parametrize("handler_later", [False, True])
def test_preprocessing_rejects_missing_or_late_prerequisite(handler_later):
    steps = [_risk_group_step()]
    if handler_later:
        steps.append(_missing_values_step())

    with pytest.raises(
        BadUserInput,
        match="nominal_column_creator.*earlier.*missing_values_handler",
    ):
        _validate(_request(preprocessing=steps))


def test_preprocessing_validates_chained_prerequisites_in_request_order():
    specs = _default_preprocessing_specs()
    specs["outlier_winsorizer"] = OutlierWinsorizer.get_specification()
    specs["nominal_column_creator"] = specs["nominal_column_creator"].model_copy(
        update={"required_preprocessing": ["outlier_winsorizer"]}
    )
    winsorizer = AnalysisPreprocessingStepDTO(
        name="outlier_winsorizer",
        variables=["age"],
        parameters={"strategies": {"age": "iqr"}},
    )

    _validate(
        _request(
            preprocessing=[_missing_values_step(), winsorizer, _risk_group_step()]
        ),
        preprocessing_steps_specs=specs,
    )
    with pytest.raises(
        BadUserInput, match="outlier_winsorizer.*missing_values_handler"
    ):
        _validate(
            _request(preprocessing=[winsorizer, _risk_group_step()]),
            preprocessing_steps_specs=specs,
        )


def test_rejects_preprocessing_filter_referencing_unavailable_variable():
    rules = {
        "high": {
            "condition": "AND",
            "rules": [{"id": "age", "operator": "greater", "value": 70}],
        }
    }

    with pytest.raises(FilterError, match="Column age does not exist"):
        _validate(
            _request(
                preprocessing=[
                    _missing_values_step(),
                    _risk_group_step(rules=rules, variables=["diagnosis"]),
                ],
            )
        )


@pytest.mark.parametrize(
    "strategies, message",
    [
        ({"age": "drop"}, "Missing: .*outcome"),
        ({"age": "unknown", "outcome": "drop"}, "unknown"),
        ({"age": "drop", "outcome": "drop", "gender": "drop"}, "age.*outcome"),
    ],
)
def test_preprocessing_strategies_follow_the_explicit_selection(strategies, message):
    request = _request(
        variables=["age", "outcome"],
        preprocessing=[
            AnalysisPreprocessingStepDTO(
                name="missing_values_handler",
                variables=["age", "outcome"],
                parameters={"strategies": strategies},
            ),
        ],
    )

    with pytest.raises(BadUserInput, match=message):
        _validate(request)


def test_preprocessing_filter_rejects_numeric_strings_for_numeric_cdes():
    rules = {
        "high": {
            "condition": "AND",
            "rules": [{"id": "age", "operator": "greater", "value": "70"}],
        }
    }

    with pytest.raises(FilterError, match="age's type: discrete"):
        _validate(
            _request(
                preprocessing=[_missing_values_step(), _risk_group_step(rules=rules)]
            )
        )


@pytest.mark.parametrize("includes_age", [False, True])
def test_longitudinal_checks_full_selection_with_fixed_cdes(includes_age):
    variables = ["age", "gender", "outcome"]
    strategies = {"age": "diff", "gender": "first", "outcome": "first"}
    if not includes_age:
        del strategies["age"]
    request = _request(
        preprocessing=[
            _missing_values_step(variables),
            AnalysisPreprocessingStepDTO(
                name="longitudinal_transformer",
                variables=list(strategies),
                parameters={
                    "visit1": 0,
                    "visit2": 1,
                    "strategies": strategies,
                },
            ),
        ],
        variables=variables,
        x=["gender"],
    )

    if includes_age:
        _validate(request)
    else:
        with pytest.raises(BadUserInput, match="requires all workflow variables.*age"):
            _validate(request)


def _int_parameter_spec(**overrides):
    fields = dict(
        label="K",
        desc="k",
        types=[ParameterType.INT],
        required=True,
        multiple=False,
        min=1,
        max=10,
    )
    fields.update(overrides)
    return {"k": ParameterSpecification(**fields)}


def _validate_parameters(value, spec):
    analysis_request_validator._validate_parameters(
        {"k": value},
        spec,
        _request().inputdata,
        _cdes(),
    )


@pytest.mark.parametrize("value", [0, 0.0, -1, True, 11])
def test_parameter_validation_rejects_out_of_range_and_bool_values(value):
    with pytest.raises(BadUserInput):
        _validate_parameters(value, _int_parameter_spec())


def test_parameter_validation_accepts_bool_for_boolean_parameters():
    spec = _int_parameter_spec(types=[ParameterType.BOOLEAN], min=None, max=None)

    _validate_parameters(False, spec)


def _dict_int_parameter_spec():
    return {
        "folds": ParameterSpecification(
            label="Folds",
            desc="Fold for each variable.",
            types=[ParameterType.DICT],
            required=True,
            multiple=False,
            dict_values_type=ParameterDictValueType.INT,
        )
    }


def _message(parameters, parameter_specs):
    with pytest.raises(BadUserInput) as exc_info:
        _validate_parameter_request(parameters, parameter_specs)
    return str(exc_info.value)


def test_out_of_range_int_returns_http_460_with_at_least_message():
    status_code, body = _post_parameter_request({"k": 0}, _int_parameter_spec())

    assert status_code == 460
    assert body == "Parameter 'K' values should be at least 1 ."
    assert "1.0" not in body
    assert "greater than" not in body


@pytest.mark.parametrize("value", [True, False])
def test_real_parameter_rejects_booleans(value):
    spec = _int_parameter_spec(types=[ParameterType.REAL], min=None, max=None)

    message = _message({"k": value}, spec)

    assert "Parameter 'K' values should be of types: ['real']." == message


def test_multi_value_int_rejects_boolean_item():
    spec = _int_parameter_spec(multiple=True, min=None, max=None)

    message = _message({"k": [1, True]}, spec)

    assert "Parameter 'K' values should be of types: ['int']." == message


def test_dict_of_ints_rejects_boolean_and_accepts_zero():
    spec = _dict_int_parameter_spec()

    message = _message({"folds": {"a": True}}, spec)

    assert message == ("Parameter 'Folds' dictionary values should be of type: int.")
    _validate_parameter_request({"folds": {"a": 0}}, spec)


def test_boolean_parameter_rejects_zero_and_accepts_true():
    spec = _int_parameter_spec(types=[ParameterType.BOOLEAN], min=None, max=None)

    message = _message({"k": 0}, spec)

    assert "Parameter 'K' values should be of types: ['boolean']." == message
    _validate_parameter_request({"k": True}, spec)


def test_int_parameter_with_minimum_zero_accepts_zero():
    _validate_parameter_request({"k": 0}, _int_parameter_spec(min=0))


def test_optional_int_rejects_zero_below_minimum_and_accepts_null():
    spec = _int_parameter_spec(required=False)

    message = _message({"k": 0}, spec)

    assert message == "Parameter 'K' values should be at least 1 ."
    _validate_parameter_request({"k": None}, spec)


def test_int_limit_messages_use_at_least_and_at_most_without_decimal():
    below = _message({"k": 0}, _int_parameter_spec())
    above = _message({"k": 11}, _int_parameter_spec())

    assert below == "Parameter 'K' values should be at least 1 ."
    assert above == "Parameter 'K' values should be at most 10 ."


def test_real_limit_messages_keep_decimal_bounds():
    spec = _int_parameter_spec(types=[ParameterType.REAL], min=0.1, max=1.0)
    below = _message({"k": 0.0}, spec)
    above = _message({"k": 1.5}, spec)

    assert below == "Parameter 'K' values should be at least 0.1 ."
    assert above == "Parameter 'K' values should be at most 1.0 ."


@pytest.mark.parametrize(
    "parameters,parameter_specs",
    [
        ({"seed": 1}, None),
        ({"k": "  "}, "int"),
        ({"k": []}, "multiple"),
        ({"k": None}, "int"),
        ({"folds": {}}, "dict"),
    ],
)
def test_blank_parameter_message_uses_label(parameters, parameter_specs):
    if parameter_specs == "multiple":
        specs = _int_parameter_spec(multiple=True, min=None, max=None)
    elif parameter_specs == "dict":
        specs = _dict_int_parameter_spec()
    elif parameter_specs is None:
        specs = {
            "k": _int_parameter_spec()["k"],
            "seed": ParameterSpecification(
                label="Seed",
                desc="Seed.",
                types=[ParameterType.INT],
                required=True,
                multiple=False,
                min=0,
            ),
        }
    else:
        specs = _int_parameter_spec()

    message = _message(parameters, specs)

    assert "should not be blank" in message
    assert "Parameter 'k'" not in message
    assert "Parameter 'folds'" not in message
    assert message.startswith("Parameter 'K'") or message.startswith(
        "Parameter 'Folds'"
    )


def test_preprocessing_parameter_rejects_zero_below_minimum():
    request = _request(
        preprocessing=[
            _missing_values_step(),
            AnalysisPreprocessingStepDTO(
                name="kmeans_cluster_creator",
                variables=["age"],
                parameters={"new_column_names": ["cluster"], "k": 0},
            ),
        ]
    )
    specs = _default_preprocessing_specs()
    specs["kmeans_cluster_creator"] = KMeansClusterCreator.get_specification()

    with pytest.raises(BadUserInput) as exc_info:
        _validate(request, preprocessing_steps_specs=specs)

    assert (
        str(exc_info.value)
        == "Parameter 'Number of clusters' values should be at least 1 ."
    )


def test_training_only_request_uses_shared_catalog():
    analysis_request_validator.validate_analysis_request(
        analysis_request_dto=_request(),
        algorithms_specs={"sample_algorithm": _algorithm_spec()},
        preprocessing_steps_specs=_default_preprocessing_specs(),
        worker_landscape_aggregator=FakeWorkerLandscapeAggregator(),
    )


def test_unknown_data_model_is_rejected():
    with pytest.raises(BadUserInput) as exc_info:
        _validate(_request(data_model="unknown:0.1"))

    assert str(exc_info.value) == "Data model 'unknown:0.1' does not exist."


def test_training_and_validation_datasets_use_shared_catalog():
    _validate(
        _request(datasets=["validation_a"], validation_datasets=["dataset_a"]),
        algorithms_specs={
            "sample_algorithm": _algorithm_spec(requires_validation_datasets=True)
        },
    )


@pytest.mark.parametrize(
    "validation_datasets",
    [["missing_dataset"], ["dataset_a", "missing_dataset"]],
)
def test_unknown_validation_dataset_is_rejected(validation_datasets):
    with pytest.raises(BadUserInput) as exc_info:
        _validate(
            _request(validation_datasets=validation_datasets),
            algorithms_specs={
                "sample_algorithm": _algorithm_spec(requires_validation_datasets=True)
            },
        )

    assert str(exc_info.value) == (
        f"Validation Datasets:'['missing_dataset']' could not be found "
        f"for data_model:{DATA_MODEL}"
    )


def test_overlapping_training_and_validation_datasets_are_rejected():
    with pytest.raises(BadUserInput) as exc_info:
        _validate(
            _request(validation_datasets=["dataset_a"]),
            algorithms_specs={
                "sample_algorithm": _algorithm_spec(requires_validation_datasets=True)
            },
        )

    assert str(exc_info.value) == (
        "Training and validation datasets overlap: ['dataset_a']"
    )


def test_unknown_training_dataset_is_reported_before_overlap():
    with pytest.raises(BadUserInput) as exc_info:
        _validate(
            _request(
                datasets=["missing_dataset"],
                validation_datasets=["missing_dataset"],
            ),
            algorithms_specs={
                "sample_algorithm": _algorithm_spec(requires_validation_datasets=True)
            },
        )

    assert str(exc_info.value) == (
        f"Datasets:'['missing_dataset']' could not be found for data_model:{DATA_MODEL}"
    )


def test_missing_validation_flow_is_reported_before_overlap():
    with pytest.raises(BadUserInput) as exc_info:
        _validate(_request(validation_datasets=["dataset_a"]))

    assert str(exc_info.value) == (
        "The algorithm does not have a validation flow, but 'validation_datasets' "
        "were provided in the 'inputdata'."
    )


def _real_algorithm_request(name, *, x, y, parameters):
    return AnalysisRequestDTO(
        inputdata=AnalysisInputDataDTO(
            data_model=DATA_MODEL,
            datasets=["dataset_a"],
            variables=[*x, *y],
        ),
        preprocessing=[
            AnalysisPreprocessingStepDTO(
                name="missing_values_handler",
                variables=[*x, *y],
                parameters={"strategies": {var: "drop" for var in [*x, *y]}},
            )
        ],
        algorithm=AnalysisAlgorithmDTO(name=name, x=x, y=y, parameters=parameters),
    )


def _validate_real_algorithm(name, **kwargs):
    algorithm_class = exareme3_algorithm_classes[name]
    return _validate(
        _real_algorithm_request(name, **kwargs),
        algorithms_specs={name: algorithm_class.get_specification()},
        preprocessing_steps_specs={
            "missing_values_handler": MissingValuesHandler.get_specification()
        },
    )


def test_logistic_regression_rejects_a_text_positive_class_for_cde_outcomes():
    with pytest.raises(BadUserInput, match="Positive class.*types"):
        _validate_real_algorithm(
            "logistic_regression",
            x=["age"],
            y=["smoker"],
            parameters={"positive_class": "1"},
        )


def test_logistic_regression_accepts_an_integer_positive_class():
    _validate_real_algorithm(
        "logistic_regression",
        x=["age"],
        y=["smoker"],
        parameters={"positive_class": 1},
    )


def test_logistic_regression_rejects_an_undeclared_integer_positive_class():
    with pytest.raises(BadUserInput, match="Positive class"):
        _validate_real_algorithm(
            "logistic_regression",
            x=["age"],
            y=["smoker"],
            parameters={"positive_class": 7},
        )


@pytest.mark.parametrize("name", ["logistic_regression", "logistic_regression_cv"])
@pytest.mark.parametrize("outcome", ["gender", "stage"])
def test_logistic_regression_requires_explicit_binarization(name, outcome):
    parameters = {"positive_class": 1}
    if name == "logistic_regression_cv":
        parameters["n_splits"] = 2
    request = _real_algorithm_request(
        name, x=["age"], y=[outcome], parameters=parameters
    )
    specs = {name: exareme3_algorithm_classes[name].get_specification()}
    with pytest.raises(BadUserInput, match="only .*binary"):
        _validate(request, algorithms_specs=specs)

    request.preprocessing.append(_binary_step(outcome))
    request.algorithm = request.algorithm.model_copy(update={"y": ["derived"]})
    prepared = _validate(request, algorithms_specs=specs)
    derived = prepared.transformed_cdes["derived"]
    assert derived.type == StatType.BINARY
    assert list(derived.enumerations) == [0, 1]


def _binary_step(source):
    return AnalysisPreprocessingStepDTO(
        name="binary_column_creator",
        variables=[source],
        parameters={
            "new_column_names": ["derived"],
            "filter": {"id": source, "operator": "equal", "value": 1},
        },
    )


@pytest.mark.parametrize("source", ["age", "smoker", "weight"])
def test_binary_creator_accepts_numeric_and_binary_sources(source):
    variables = ["gender", "outcome", source]
    step = _binary_step(source)
    if source == "weight":
        step.parameters["filter"] = {"id": source, "operator": "greater", "value": 65.5}
    steps = [_missing_values_step(variables), step]
    _validate(_request(variables=variables, preprocessing=steps))


@pytest.mark.parametrize("invalid", [None, {}, [], "invalid"])
def test_binary_creator_requires_one_filter(invalid):
    step = _binary_step("diagnosis")
    step.parameters["filter"] = invalid
    with pytest.raises(BadUserInput, match="Positive filter"):
        _validate(_request(preprocessing=[_missing_values_step(), step]))


@pytest.mark.parametrize(
    "invalid",
    [
        {"id": "age", "operator": "greater", "value": 65},
        {"id": "diagnosis", "operator": "equal", "value": "1"},
        {"id": "diagnosis", "operator": "equal"},
        {"condition": "OR", "rules": [None]},
        {"id": [], "operator": "equal", "value": 1},
        {"id": "diagnosis", "operator": [], "value": 1},
    ],
)
def test_binary_creator_validates_filter_against_selected_variables(invalid):
    step = _binary_step("diagnosis")
    step.parameters["filter"] = invalid
    with pytest.raises(FilterError):
        _validate(_request(preprocessing=[_missing_values_step(), step]))


def test_logistic_regression_rejects_a_non_categorical_outcome():
    with pytest.raises(BadUserInput, match="'age'.*should be categorical"):
        _validate_real_algorithm(
            "logistic_regression",
            x=["gender"],
            y=["age"],
            parameters={"positive_class": 1},
        )


def test_glmm_ordinal_accepts_an_ordinal_outcome_and_derives_the_order():
    _validate_real_algorithm(
        "glmm_ordinal",
        x=["age", "gender"],
        y=["stage"],
        parameters={"grouping_var": ["gender"]},
    )


@pytest.mark.parametrize("outcome", ["outcome", "smoker"])
def test_glmm_ordinal_rejects_a_non_ordinal_outcome(outcome):
    with pytest.raises(BadUserInput, match=f"'{outcome}'.*only \\['ordinal'\\]"):
        _validate_real_algorithm(
            "glmm_ordinal",
            x=["age", "gender"],
            y=[outcome],
            parameters={"grouping_var": ["gender"], "category_order": [1, 2]},
        )


def test_cox_regression_accepts_a_binary_event_variable():
    _validate_real_algorithm(
        "cox_regression_classical",
        x=["smoker", "gender"],
        y=["age"],
        parameters={"event_var": "smoker", "positive_class": 1},
    )


@pytest.mark.parametrize("name", ["cox_regression_classical", "cox_regression_stacked"])
def test_cox_regression_requires_positive_class(name):
    with pytest.raises(BadUserInput, match="Event of interest"):
        _validate_real_algorithm(
            name,
            x=["smoker", "gender"],
            y=["age"],
            parameters={"event_var": "smoker"},
        )


@pytest.mark.parametrize("x_code", [0, 1])
@pytest.mark.parametrize("y_code", [0, 1])
def test_fisher_exact_accepts_independent_positive_classes(x_code, y_code):
    _validate_real_algorithm(
        "fisher_exact",
        x=["smoker"],
        y=["event"],
        parameters={"positive_class_x": x_code, "positive_class_y": y_code},
    )


@pytest.mark.parametrize("slot, role", [("x", "factor"), ("y", "outcome")])
@pytest.mark.parametrize("invalid", [None, "0", False, 2])
def test_fisher_exact_requires_both_integer_codes(slot, role, invalid):
    parameters = {"positive_class_x": 1, "positive_class_y": 1}
    if invalid is None:
        del parameters[f"positive_class_{slot}"]
    else:
        parameters[f"positive_class_{slot}"] = invalid
    with pytest.raises(BadUserInput, match=f"Positive {role} class"):
        _validate_real_algorithm(
            "fisher_exact", x=["smoker"], y=["event"], parameters=parameters
        )


def test_fisher_exact_rejects_a_nominal_variable_even_with_two_levels():
    with pytest.raises(BadUserInput, match="'gender'.*only \\['binary'\\]"):
        _validate_real_algorithm(
            "fisher_exact",
            x=["gender"],
            y=["smoker"],
            parameters={"positive_class_x": 1, "positive_class_y": 1},
        )


def test_source_inputdata_holds_dataset_codes_for_requested_labels():
    inputdata = analysis_request_validator._build_source_inputdata(_request(), _cdes())

    assert inputdata.datasets == [1]


def test_longitudinal_transformer_rejects_string_visit1():
    request = _request(
        preprocessing=[
            _missing_values_step(["age", "gender"]),
            AnalysisPreprocessingStepDTO(
                name="longitudinal_transformer",
                variables=["age", "gender"],
                parameters={
                    "visit1": "0",
                    "visit2": 1,
                    "strategies": {"age": "diff", "gender": "first"},
                },
            ),
        ],
        variables=["age", "gender"],
        x=["gender"],
        y=["age"],
    )

    with pytest.raises(BadUserInput, match="1st Visit"):
        _validate(
            request,
            algorithms_specs={
                "sample_algorithm": _algorithm_spec(
                    y_types=(StatType.CONTINUOUS, StatType.DISCRETE),
                    x_types=(StatType.NOMINAL,),
                )
            },
        )


def test_glmm_ordinal_rejects_string_category_order():
    with pytest.raises(BadUserInput, match="Ordinal category order"):
        _validate_real_algorithm(
            "glmm_ordinal",
            x=["age", "gender"],
            y=["stage"],
            parameters={
                "grouping_var": ["gender"],
                "category_order": ["1", "2"],
            },
        )


def test_ttest_independent_with_derived_categorical_accepts_int_and_rejects_text():
    ttest_spec = exareme3_algorithm_classes["ttest_independent"].get_specification()
    preprocessing_specs = {
        "nominal_column_creator": NominalColumnCreator.get_specification(),
        "missing_values_handler": MissingValuesHandler.get_specification(),
    }

    missing_step = _missing_values_step(("age", "diagnosis"))
    valid_request = AnalysisRequestDTO(
        inputdata=AnalysisInputDataDTO(
            data_model=DATA_MODEL,
            datasets=["dataset_a"],
            variables=["age", "diagnosis"],
        ),
        preprocessing=[missing_step, _risk_group_step()],
        algorithm=AnalysisAlgorithmDTO(
            name="ttest_independent",
            x=["risk_group"],
            y=["age"],
            parameters={
                "alt_hypothesis": "two-sided",
                "alpha": 0.05,
                "groupA": 1,
                "groupB": 3,
            },
        ),
    )
    _validate(
        valid_request,
        algorithms_specs={"ttest_independent": ttest_spec},
        preprocessing_steps_specs=preprocessing_specs,
    )

    invalid_request = AnalysisRequestDTO(
        inputdata=AnalysisInputDataDTO(
            data_model=DATA_MODEL,
            datasets=["dataset_a"],
            variables=["age", "diagnosis"],
        ),
        preprocessing=[missing_step, _risk_group_step()],
        algorithm=AnalysisAlgorithmDTO(
            name="ttest_independent",
            x=["risk_group"],
            y=["age"],
            parameters={
                "alt_hypothesis": "two-sided",
                "alpha": 0.05,
                "groupA": "high",
                "groupB": "low",
            },
        ),
    )
    with pytest.raises(BadUserInput, match="Group A"):
        _validate(
            invalid_request,
            algorithms_specs={"ttest_independent": ttest_spec},
            preprocessing_steps_specs=preprocessing_specs,
        )
