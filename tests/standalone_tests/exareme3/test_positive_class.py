import numpy as np
import pandas as pd
import pytest

from exaflow.algorithms.exareme3.utils.positive_class import encode_positive_class
from exaflow.algorithms.exareme3.utils.positive_class import (
    require_binary_positive_class,
)
from exaflow.algorithms.exareme3.utils.positive_class import (
    require_outcome_positive_class,
)
from exaflow.datatypes import CATEGORICAL_STAT_TYPES
from exaflow.worker_communication import BadUserInput

METADATA = {
    "event": {"type": "binary", "enumerations": {0: "Alive", 1: "Dead"}},
    "grade": {"type": "ordinal", "enumerations": {1: "a", 2: "b"}},
    "grade0": {"type": "ordinal", "enumerations": {0: "a", 1: "b", 2: "c"}},
    "stage": {"type": "nominal", "enumerations": {1: "I", 2: "II"}},
    "weight": {"type": "continuous"},
}


@pytest.mark.parametrize("dtype", ["Int32", "Int64", "int64"])
@pytest.mark.parametrize("code, expected", [(1, [1, 0, 1]), (0, [0, 1, 0])])
def test_binary_event_coding(dtype, code, expected):
    events = encode_positive_class(pd.Series([1, 0, 1], dtype=dtype), code)

    assert events.dtype == np.dtype(float)
    np.testing.assert_array_equal(events, expected)


@pytest.mark.parametrize("code", [0, 1])
def test_missing_outcomes_are_never_events(code):
    events = encode_positive_class(pd.Series([pd.NA], dtype="Int32"), code)
    np.testing.assert_array_equal(events, [0.0])


def test_a_declared_level_is_accepted():
    require_binary_positive_class(METADATA, "event", 1, role="event variable")


@pytest.mark.parametrize(
    "positive_class", ["1", "2", "Dead", None, True, False, 1.0, 2]
)
def test_an_undeclared_level_is_rejected(positive_class):
    with pytest.raises(BadUserInput, match="positive_class"):
        require_binary_positive_class(
            METADATA, "event", positive_class, role="event variable"
        )


def test_a_non_binary_variable_is_rejected():
    with pytest.raises(BadUserInput, match="requires a 'binary' variable"):
        require_binary_positive_class(METADATA, "grade", 1, role="event variable")


@pytest.mark.parametrize(
    "variable, level", [("event", 1), ("grade0", 2), ("stage", 1)]
)
def test_outcome_accepts_allowed_categorical_types(variable, level):
    require_outcome_positive_class(
        METADATA,
        variable,
        level,
        role="outcome",
        allowed_stat_types=CATEGORICAL_STAT_TYPES,
    )


def test_outcome_rejects_a_continuous_variable():
    with pytest.raises(BadUserInput, match="requires one of"):
        require_outcome_positive_class(
            METADATA,
            "weight",
            1,
            role="outcome",
            allowed_stat_types=CATEGORICAL_STAT_TYPES,
        )


def test_outcome_rejects_an_undeclared_level():
    with pytest.raises(BadUserInput, match="positive_class"):
        require_outcome_positive_class(
            METADATA,
            "stage",
            3,
            role="outcome",
            allowed_stat_types=CATEGORICAL_STAT_TYPES,
        )


@pytest.mark.parametrize("positive_class", ["1", None, True, 1.0])
def test_outcome_rejects_a_non_integer_positive_class(positive_class):
    with pytest.raises(BadUserInput, match="integer code"):
        require_outcome_positive_class(
            METADATA,
            "stage",
            positive_class,
            role="outcome",
            allowed_stat_types=CATEGORICAL_STAT_TYPES,
        )


def test_outcome_still_rejects_bad_binary_codes():
    metadata = {
        "bad": {"type": "binary", "enumerations": {0: "a", 1: "b", 2: "c"}},
    }
    with pytest.raises(BadUserInput, match="codes 0 and 1 in that order"):
        require_outcome_positive_class(
            metadata,
            "bad",
            1,
            role="outcome",
            allowed_stat_types=CATEGORICAL_STAT_TYPES,
        )


def test_outcome_rejects_bad_ordinal_codes():
    metadata = {
        "grade_bad": {"type": "ordinal", "enumerations": {1: "a", 2: "b"}},
    }
    with pytest.raises(BadUserInput, match="contiguous codes 0..K-1"):
        require_outcome_positive_class(
            metadata,
            "grade_bad",
            1,
            role="outcome",
            allowed_stat_types=CATEGORICAL_STAT_TYPES,
        )


def test_outcome_rejects_bad_nominal_codes():
    metadata = {
        "stage_bad": {"type": "nominal", "enumerations": {0: "a", 1: "b"}},
    }
    with pytest.raises(BadUserInput, match="must start from 1"):
        require_outcome_positive_class(
            metadata,
            "stage_bad",
            1,
            role="outcome",
            allowed_stat_types=CATEGORICAL_STAT_TYPES,
        )
