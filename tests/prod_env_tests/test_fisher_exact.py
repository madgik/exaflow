from pathlib import Path

import pytest

from tests.algorithm_validation_tests.exareme3.conftest import analysis_request
from tests.algorithm_validation_tests.exareme3.conftest import parse_response
from tests.algorithm_validation_tests.exareme3.helpers import get_test_params

algorithm_name = "fisher_exact"

expected_file = Path(__file__).parent / "expected" / f"{algorithm_name}_expected.json"


@pytest.mark.parametrize("test_input, expected", get_test_params(expected_file))
def test_fisher_exact(test_input, expected):
    response = analysis_request(algorithm_name, test_input)
    result = parse_response(response)
    assert result["odds_ratio"] == pytest.approx(expected["odds_ratio"])
    assert result["p_value"] == pytest.approx(expected["p_value"])
    assert result["x_labels"] == [1, 0]
    assert result["y_labels"] == [0, 1]
