import numpy as np
import pandas as pd
import pytest

from exaflow.algorithms.exareme3.utils.positive_class import encode_positive_class
from exaflow.algorithms.exareme3.utils.positive_class import (
    require_binary_positive_class,
)
from exaflow.worker_communication import BadUserInput

METADATA = {
    "event": {"type": "binary", "enumerations": {0: "Alive", 1: "Dead"}},
    "grade": {"type": "ordinal", "enumerations": {1: "a", 2: "b"}},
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


@pytest.mark.parametrize("code", [0, 1])
def test_a_declared_level_is_accepted(code):
    require_binary_positive_class(METADATA, "event", code, role="event variable")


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
