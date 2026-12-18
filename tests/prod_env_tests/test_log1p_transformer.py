"""Public HTTP contract and independent fixture references for log1p_transformer."""

import numpy as np
import pytest

from tests.prod_env_tests.pointwise_transformer_helpers import SOURCE
from tests.prod_env_tests.pointwise_transformer_helpers import (
    assert_invalid_contract_then_valid,
)
from tests.prod_env_tests.pointwise_transformer_helpers import (
    assert_negative_domain_failure_then_valid,
)
from tests.prod_env_tests.pointwise_transformer_helpers import (
    assert_public_specification,
)
from tests.prod_env_tests.pointwise_transformer_helpers import (
    assert_transformed_outputs,
)

NAME = "log1p_transformer"


def test_log1p_transformer_public_specification():
    assert_public_specification(NAME)


@pytest.mark.parametrize(
    "datasets", [["EDSD_0"], ["EDSD_0", "EDSD_1", "EDSD_2", "EDSD_3"]]
)
@pytest.mark.parametrize(
    "sources",
    [
        [SOURCE],
        ["righthippocampus", SOURCE],
        ["leftamygdala", SOURCE, "righthippocampus"],
    ],
)
def test_log1p_transformer_preserves_sources_and_exposes_ordered_outputs(
    datasets, sources
):
    assert_transformed_outputs(NAME, np.log1p, sources, datasets)


@pytest.mark.parametrize(
    "selected, overrides",
    [
        ([SOURCE], {"new_column_names": [SOURCE]}),
        ([SOURCE, "righthippocampus"], {}),
        ([SOURCE, SOURCE], {"new_column_names": ["a", "b"]}),
        ([SOURCE], {"reusable_preprocessing": {}}),
    ],
)
def test_log1p_transformer_invalid_contract_then_valid_request(selected, overrides):
    assert_invalid_contract_then_valid(NAME, selected, overrides)


@pytest.mark.parametrize(
    "datasets", [["EDSD_0"], ["EDSD_0", "EDSD_1", "EDSD_2", "EDSD_3"]]
)
def test_log1p_transformer_negative_domain_failure_preserves_next_request(datasets):
    assert_negative_domain_failure_then_valid(NAME, datasets)
