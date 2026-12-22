"""Select the declared binary code treated as the positive class."""

from typing import Any
from typing import Dict

import numpy as np
import pandas as pd

from exaflow.algorithms.exareme3.utils.stat_types import require_declared_level
from exaflow.algorithms.exareme3.utils.stat_types import require_stat_type
from exaflow.datatypes import StatType
from exaflow.datatypes import is_integer_code
from exaflow.worker_communication import BadUserInput


def require_binary_positive_class(
    metadata: Dict[str, Dict[str, Any]],
    variable: str,
    positive_class: Any,
    *,
    role: str,
    parameter: str = "positive_class",
) -> None:
    """Check ``variable`` is binary and ``positive_class`` is one of its declared levels."""
    require_stat_type(metadata, variable, StatType.BINARY, role=role)
    if not is_integer_code(positive_class):
        raise BadUserInput(f"Parameter '{parameter}' must be an integer code.")
    require_declared_level(metadata, variable, positive_class, parameter=parameter)


def encode_positive_class(series: pd.Series, positive_class: int) -> np.ndarray:
    """Compare the outcome's declared codes with the validated positive-class
    code without coercion."""
    # Nullable integer columns propagate NA through eq; a missing level is
    # never the positive class.
    return series.eq(positive_class).fillna(False).to_numpy(dtype=float, copy=False)
