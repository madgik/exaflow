import re

import pytest

from tests.prod_env_tests.analysis_client import assert_failure
from tests.prod_env_tests.analysis_client import parse_response
from tests.prod_env_tests.analysis_client import submit_analysis


def get_parametrization_list_exception_cases():
    parametrization_list = []

    # ~~~~~~~~~~exception case 1~~~~~~~~~~
    algorithm_name = "logistic_regression"
    request_dict = {
        "wrong_name": {
            "data_model": "dementia:0.1",
            "datasets": ["test_dataset1", "test_dataset2"],
            "x": ["test_cde1", "test_cde2"],
            "y": ["test_cde3"],
        }
    }
    expected_response = (
        "invalid_request",
        "Request does not match the analysis schema or identifiers.",
    )
    parametrization_list.append((algorithm_name, request_dict, expected_response))

    # ~~~~~~~~~~exception case 2~~~~~~~~~~
    algorithm_name = "logistic_regression"
    request_dict = {
        "inputdata": {
            "data_model": "non_existing",
            "datasets": ["test_dataset1", "test_dataset2"],
            "variables": ["test_cde1", "test_cde2", "test_cde3"],
        },
        "preprocessing": [
            {
                "name": "missing_values_handler",
                "variables": ["test_cde1", "test_cde2", "test_cde3"],
                "parameters": {
                    "strategies": {
                        "test_cde1": "drop",
                        "test_cde2": "drop",
                        "test_cde3": "drop",
                    }
                },
            }
        ],
        "algorithm": {
            "name": algorithm_name,
            "x": ["test_cde1", "test_cde2"],
            "y": ["test_cde3"],
            "parameters": None,
        },
    }

    expected_response = ("BadUserInput", "Data model .* does not exist.*")
    parametrization_list.append((algorithm_name, request_dict, expected_response))

    # ~~~~~~~~~~exception case 3~~~~~~~~~~
    algorithm_name = "logistic_regression"
    request_dict = {
        "inputdata": {
            "data_model": "dementia:0.1",
            "datasets": ["EDSD_0"],
            "variables": ["lefthippocampus", "alzheimerstatus"],
            "filters": {
                "condition": "AND",
                "rules": [
                    {
                        "condition": "OR",
                        "rules": [
                            {
                                "id": "subjectage",
                                "field": "subjectage",
                                "type": "real",
                                "input": "number",
                                "operator": "greater",
                                "value": 200.0,
                            }
                        ],
                    }
                ],
                "valid": True,
            },
        },
        "preprocessing": [
            {
                "name": "missing_values_handler",
                "variables": ["lefthippocampus", "alzheimerstatus"],
                "parameters": {
                    "strategies": {
                        "lefthippocampus": "drop",
                        "alzheimerstatus": "drop",
                    }
                },
            }
        ],
        "algorithm": {
            "name": algorithm_name,
            "x": ["lefthippocampus"],
            "y": ["alzheimerstatus"],
            "parameters": {"positive_class": 0},
        },
    }

    expected_response = (
        "insufficient_data",
        "Insufficient data for this analysis.",
    )
    parametrization_list.append((algorithm_name, request_dict, expected_response))

    return parametrization_list


@pytest.mark.parametrize(
    "algorithm_name, request_dict, expected_response",
    get_parametrization_list_exception_cases(),
)
def test_analysis_error(algorithm_name, request_dict, expected_response):
    if "algorithm" in request_dict:
        request_dict["algorithm"] = {
            **request_dict["algorithm"],
            "name": algorithm_name,
        }
    code, pattern = expected_response
    message = assert_failure(submit_analysis(request_dict), code)
    assert re.search(pattern, message)


def test_analysis_with_request_id():
    algorithm_name = "pca"
    request_dict = {
        "inputdata": {
            "data_model": "dementia:0.1",
            "datasets": [
                "DESD-synthdata_8",
            ],
            "filters": None,
            "variables": ["lefthippocampus"],
        },
        "preprocessing": [
            {
                "name": "missing_values_handler",
                "variables": ["lefthippocampus"],
                "parameters": {"strategies": {"lefthippocampus": "drop"}},
            }
        ],
        "algorithm": {
            "name": algorithm_name,
            "x": None,
            "y": ["lefthippocampus"],
            "parameters": None,
        },
        "request_id": "89aace55-60e8-4b29-958b-84cca8785120",
    }
    parse_response(submit_analysis(request_dict))
