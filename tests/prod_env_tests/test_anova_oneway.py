from pathlib import Path

import pytest

from tests.algorithm_validation_tests.exareme3.helpers import get_test_params
from tests.prod_env_tests.analysis_client import analysis_request
from tests.prod_env_tests.analysis_client import parse_response

algorithm_name = "anova_oneway"

expected_file = Path(__file__).parent / "expected" / f"{algorithm_name}_expected.json"


@pytest.mark.parametrize(
    "test_input, expected",
    get_test_params(expected_file),
)
def test_anova_algorithm(test_input, expected):
    response = analysis_request(algorithm_name, test_input)
    result = parse_response(response)

    # this test only ensures that the algorithm runs smoothly without errors
    assert result
