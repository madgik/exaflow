from pathlib import Path

import pytest

from tests.algorithm_validation_tests.exareme3.helpers import get_test_params
from tests.prod_env_tests.analysis_client import analysis_request
from tests.prod_env_tests.analysis_client import parse_response

algorithm_name = "chi_squared"

expected_file = Path(__file__).parent / "expected" / f"{algorithm_name}_expected.json"


@pytest.mark.parametrize("test_input, expected", get_test_params(expected_file))
def test_chi_squared(test_input, expected):
    response = analysis_request(algorithm_name, test_input)
    result = parse_response(response)

    assert "chi2" in result
    assert "p_value" in result
    assert "dof" in result
    assert "expected" in result
