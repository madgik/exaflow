from copy import deepcopy

from tests.algorithm_validation_tests.exareme3.conftest import analysis_request

base_logistic_input = {
    "inputdata": {
        "variables": [
            "alzheimerbroadcategory",
            "rightttgtransversetemporalgyrus",
            "leftpinsposteriorinsula",
            "leftpoparietaloperculum",
            "rightptplanumtemporale",
            "leftventraldc",
        ],
        "data_model": "dementia:0.1",
        "datasets": ["ppmi0", "desd-synthdata0"],
        "filters": None,
    },
    "algorithm": {
        "x": [
            "rightttgtransversetemporalgyrus",
            "leftpinsposteriorinsula",
            "leftpoparietaloperculum",
            "rightptplanumtemporale",
            "leftventraldc",
        ],
        "y": ["alzheimerbroadcategory"],
        "parameters": {"positive_class": "Other"},
    },
}


base_pca_input = {
    "inputdata": {
        "variables": ["lefthippocampus"],
        "data_model": "dementia:0.1",
        "datasets": ["desd-synthdata8"],
        "filters": None,
    },
    "algorithm": {"x": None, "y": ["lefthippocampus"], "parameters": None},
}


base_describe_input = {
    "inputdata": {
        "variables": [
            "subjectageyears",
            "rightpallidum",
            "ppmicategory",
            "adnicategory",
            "edsdcategory",
            "handedness",
            "dataset",
            "apoe4",
        ],
        "data_model": "dementia:0.1",
        "datasets": [
            "edsd3",
            "edsd2",
            "edsd8",
            "desd-synthdata0",
            "ppmi8",
            "desd-synthdata5",
            "ppmi5",
            "desd-synthdata8",
            "desd-synthdata4",
            "edsd6",
        ],
        "filters": None,
    },
    "algorithm": {
        "x": [],
        "y": [
            "subjectageyears",
            "rightpallidum",
            "ppmicategory",
            "adnicategory",
            "edsdcategory",
            "handedness",
            "dataset",
            "apoe4",
        ],
        "parameters": {},
    },
}


def test_missing_values_handler_single_variable_median_strategy():
    payload = deepcopy(base_pca_input)
    payload["preprocessing"] = [
        {
            "name": "missing_values_handler",
            "variables": ["lefthippocampus"],
            "parameters": {"strategies": {"lefthippocampus": "median"}},
        }
    ]

    response = analysis_request("pca", payload, drop_na=False)
    assert response.status_code == 200, f"{response.status_code}: {response.content}"


def _handler_step(payload, strategies, *, fill_values=None):
    variables = payload["inputdata"]["variables"]
    parameters = {
        "strategies": {
            variable: strategies.get(variable, "drop") for variable in variables
        }
    }
    if fill_values is not None:
        parameters["fill_values"] = fill_values
    return {
        "name": "missing_values_handler",
        "variables": variables,
        "parameters": parameters,
    }


def test_missing_values_handler_per_variable_strategies():
    payload = deepcopy(base_describe_input)
    variables = ["subjectageyears", "rightpallidum"]
    payload["inputdata"]["variables"] = variables
    payload["algorithm"]["y"] = variables
    payload["preprocessing"] = [
        _handler_step(
            payload,
            {"subjectageyears": "mean", "rightpallidum": "constant"},
            fill_values={"rightpallidum": 0.0},
        )
    ]

    response = analysis_request("describe", payload, drop_na=False)
    assert response.status_code == 200, f"{response.status_code}: {response.content}"


def test_missing_values_handler_rejects_fill_values_outside_categorical_enums():
    payload = deepcopy(base_describe_input)
    invalid_value = "__not_in_apoe4_enums__"
    payload["preprocessing"] = [
        _handler_step(
            payload, {"apoe4": "constant"}, fill_values={"apoe4": invalid_value}
        )
    ]

    response = analysis_request("describe", payload, drop_na=False)
    assert response.status_code == 460, f"{response.status_code}: {response.content}"
    assert b"categorical enum codes" in response.content


def test_missing_values_handler_rejects_non_string_fill_value_for_categorical():
    payload = deepcopy(base_describe_input)
    payload["preprocessing"] = [
        _handler_step(payload, {"apoe4": "constant"}, fill_values={"apoe4": 1})
    ]

    response = analysis_request("describe", payload, drop_na=False)
    assert response.status_code == 460, f"{response.status_code}: {response.content}"
    assert b"text categorical enum code" in response.content


def test_missing_values_handler_rejects_mean_for_categorical_variable():
    payload = deepcopy(base_logistic_input)
    payload["preprocessing"] = [
        _handler_step(payload, {"alzheimerbroadcategory": "mean"})
    ]

    response = analysis_request("logistic_regression", payload, drop_na=False)
    assert response.status_code == 460, f"{response.status_code}: {response.content}"
    assert b"can only be used for numerical variables" in response.content


def test_missing_values_handler_rejects_constant_categorical_without_fill_values():
    payload = deepcopy(base_logistic_input)
    payload["preprocessing"] = [
        _handler_step(payload, {"alzheimerbroadcategory": "constant"})
    ]

    response = analysis_request("logistic_regression", payload, drop_na=False)
    assert response.status_code == 460, f"{response.status_code}: {response.content}"
    assert b"requires 'fill_values[alzheimerbroadcategory]'" in response.content


def test_missing_values_handler_rejects_fill_values_for_non_constant_strategy():
    payload = deepcopy(base_logistic_input)
    payload["preprocessing"] = [
        _handler_step(
            payload,
            {"rightttgtransversetemporalgyrus": "mean"},
            fill_values={"rightttgtransversetemporalgyrus": 0.0},
        )
    ]

    response = analysis_request("logistic_regression", payload, drop_na=False)
    assert response.status_code == 460, f"{response.status_code}: {response.content}"
    assert b"can only be provided when strategy is 'constant'" in response.content
