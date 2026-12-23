from pathlib import Path

import pytest

from tests.algorithm_validation_tests.exareme3.helpers import get_test_params
from tests.prod_env_tests.analysis_client import analysis_request
from tests.prod_env_tests.analysis_client import parse_response

expected_file = (
    Path(__file__).parent / "expected" / "logistic_regression_cv_expected.json"
)


@pytest.mark.parametrize("test_input, _", get_test_params(expected_file))
def test_logistic_regression_cv(test_input, _):
    response = analysis_request("logistic_regression_cv", test_input)
    result = parse_response(response)
    assert result
