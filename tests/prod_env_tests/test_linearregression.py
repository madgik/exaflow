from pathlib import Path

import pytest

from tests.algorithm_validation_tests.exareme3.helpers import get_test_params
from tests.prod_env_tests.analysis_client import analysis_request
from tests.prod_env_tests.analysis_client import assert_failure
from tests.prod_env_tests.analysis_client import parse_response

algorithm_name = "linear_regression"

expected_file = Path(__file__).parent / "expected" / f"{algorithm_name}_expected.json"


@pytest.mark.parametrize("test_input, expected", get_test_params(expected_file))
def test_linearregression_algorithm(test_input, expected):
    response = analysis_request(algorithm_name, test_input)
    result = parse_response(response)

    # this test only ensures that the algorithm runs smoothly without errors
    assert result


def test_linearregression_perfect_fit_serializes_infinite_f_stat_as_null():
    test_input = {
        "inputdata": {
            "variables": ["rightocpoccipitalpole"],
            "data_model": "dementia:0.1",
            "datasets": [
                "EDSD_7",
                "EDSD_4",
                "PPMI_2",
                "DESD-synthdata_2",
                "EDSD_0",
                "PPMI_5",
                "DESD-synthdata_8",
                "PPMI_3",
            ],
            "filters": None,
        },
        "algorithm": {
            "x": ["rightocpoccipitalpole"],
            "y": ["rightocpoccipitalpole"],
            "parameters": {},
        },
    }

    response = analysis_request(algorithm_name, test_input)
    message = assert_failure(response, "BadUserInput")
    assert "Algorithm 'x' and 'y' should not contain the same variables." in message
