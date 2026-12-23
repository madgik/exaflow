import pytest

from tests.algorithm_validation_tests.exareme3.test_naive_bayes_categorical import (
    cv_inputs,
)
from tests.algorithm_validation_tests.exareme3.test_naive_bayes_gaussian import (
    get_test_inputs,
)
from tests.prod_env_tests.analysis_client import analysis_request
from tests.prod_env_tests.analysis_client import parse_response


@pytest.mark.parametrize("test_input", get_test_inputs(cv_inputs))
def test_naive_bayes_gaussian_cv(test_input):
    response = analysis_request("naive_bayes_categorical_cv", test_input)
    result = parse_response(response)

    assert result
