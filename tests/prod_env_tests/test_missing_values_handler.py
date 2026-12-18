from copy import deepcopy

import pytest

from tests.algorithm_validation_tests.exareme3.conftest import analysis_request

base_logistic_input = {
    "inputdata": {
        "variables": [
            "alzheimerstatus",
            "rightttgtransversetemporalgyrus",
            "leftpinsposteriorinsula",
            "leftpoparietaloperculum",
            "rightptplanumtemporale",
            "leftventraldc",
        ],
        "data_model": "dementia:0.1",
        "datasets": ["PPMI_0", "DESD-synthdata_0"],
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
        "y": ["alzheimerstatus"],
        "parameters": {"positive_class": 0},
    },
}


base_pca_input = {
    "inputdata": {
        "variables": ["lefthippocampus"],
        "data_model": "dementia:0.1",
        "datasets": ["DESD-synthdata_8"],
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
            "EDSD_3",
            "EDSD_2",
            "EDSD_8",
            "DESD-synthdata_0",
            "PPMI_8",
            "DESD-synthdata_5",
            "PPMI_5",
            "DESD-synthdata_8",
            "DESD-synthdata_4",
            "EDSD_6",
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


@pytest.mark.parametrize(
    "invalid_value", [99, "1"], ids=["unknown-code", "string-code"]
)
def test_missing_values_handler_rejects_fill_values_outside_categorical_enums(
    invalid_value,
):
    payload = deepcopy(base_describe_input)
    payload["preprocessing"] = [
        _handler_step(
            payload, {"apoe4": "constant"}, fill_values={"apoe4": invalid_value}
        )
    ]

    response = analysis_request("describe", payload, drop_na=False)
    assert response.status_code == 460, f"{response.status_code}: {response.content}"
    assert b"categorical enum codes" in response.content


def test_missing_values_handler_imputes_categorical_with_integer_code():
    payload = {
        "inputdata": {
            "data_model": "dementia:0.1",
            "datasets": ["EDSD_2"],
            "variables": ["edsdcategory"],
        },
        "algorithm": {"y": ["edsdcategory"]},
        "preprocessing": [
            {
                "name": "missing_values_handler",
                "variables": ["edsdcategory"],
                "parameters": {
                    "strategies": {"edsdcategory": "constant"},
                    "fill_values": {"edsdcategory": 1},
                },
            }
        ],
    }

    response = analysis_request("describe", payload, drop_na=False)
    assert response.status_code == 200, f"{response.status_code}: {response.content}"
    summary = next(
        record["data"]
        for record in response.json()["featurewise"]
        if record["dataset"] == "all datasets"
    )
    assert summary["num_na"] == 0
    assert summary["counts"] == {"1": 26, "2": 9, "3": 18}


def test_missing_values_handler_rejects_mean_for_categorical_variable():
    payload = deepcopy(base_logistic_input)
    payload["preprocessing"] = [
        _handler_step(payload, {"alzheimerstatus": "mean"})
    ]

    response = analysis_request("logistic_regression", payload, drop_na=False)
    assert response.status_code == 460, f"{response.status_code}: {response.content}"
    assert b"can only be used for numerical variables" in response.content


def test_missing_values_handler_rejects_constant_categorical_without_fill_values():
    payload = deepcopy(base_logistic_input)
    payload["preprocessing"] = [
        _handler_step(payload, {"alzheimerstatus": "constant"})
    ]

    response = analysis_request("logistic_regression", payload, drop_na=False)
    assert response.status_code == 460, f"{response.status_code}: {response.content}"
    assert b"requires 'fill_values[alzheimerstatus]'" in response.content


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
