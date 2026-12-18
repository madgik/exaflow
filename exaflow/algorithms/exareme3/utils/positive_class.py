"""Shared handling of the ``positive_class`` parameter of outcome-selecting algorithms.

Logistic regression, its cross-validated variant, the binary GLMM and both Cox
regressions select the level of the outcome variable that counts as the
positive outcome (event) with ``positive_class``. The parameter is always
required and must be one of the levels declared for the variable; nothing is
inferred from the stored values. Logistic-style algorithms binarise the
outcome with :func:`encode_positive_class`, so their outcome may be binary,
ordinal or nominal; the GLMM and Cox regressions remain binary-only.
"""

from typing import Any
from typing import Dict
from typing import Iterable

import numpy as np
import pandas as pd

from exaflow.algorithms.exareme3.utils.metadata_enums import get_enum_codes
from exaflow.algorithms.exareme3.utils.stat_types import require_declared_level
from exaflow.algorithms.exareme3.utils.stat_types import require_stat_type
from exaflow.datatypes import StatType
from exaflow.datatypes import is_integer_code
from exaflow.datatypes import validate_enumeration_codes
from exaflow.worker_communication import BadUserInput


def require_binary_positive_class(
    metadata: Dict[str, Dict[str, Any]],
    variable: str,
    positive_class: Any,
    *,
    role: str,
) -> None:
    """Check ``variable`` is binary and ``positive_class`` is one of its declared levels."""
    require_stat_type(metadata, variable, StatType.BINARY, role=role)
    if not is_integer_code(positive_class):
        raise BadUserInput("Parameter 'positive_class' must be an integer code.")
    require_declared_level(
        metadata, variable, positive_class, parameter="positive_class"
    )


def require_outcome_positive_class(
    metadata: Dict[str, Dict[str, Any]],
    variable: str,
    positive_class: Any,
    *,
    role: str,
    allowed_stat_types: Iterable[StatType],
) -> None:
    """Check the outcome type and that ``positive_class`` is a declared integer level.

    Like :func:`require_binary_positive_class`, but the outcome may be any of
    ``allowed_stat_types`` (for example binary, ordinal or nominal); the
    outcome is binarised later with :func:`encode_positive_class`. Every
    categorical outcome must still declare valid integer enumeration codes.
    """
    actual = (metadata.get(variable) or {}).get("type")
    if actual not in allowed_stat_types:
        allowed = [
            allowed_type.value
            if isinstance(allowed_type, StatType)
            else str(allowed_type)
            for allowed_type in allowed_stat_types
        ]
        raise BadUserInput(
            f"The {role} '{variable}' has type "
            f"'{actual.value if isinstance(actual, StatType) else actual}' but the "
            f"algorithm requires one of {allowed}. Variable types are matched "
            "exactly and are never converted."
        )
    if actual in (StatType.BINARY, StatType.ORDINAL, StatType.NOMINAL):
        try:
            validate_enumeration_codes(actual, get_enum_codes(metadata, variable))
        except ValueError as exc:
            raise BadUserInput(f"The {role} '{variable}': {exc}") from exc
    if not is_integer_code(positive_class):
        raise BadUserInput("Parameter 'positive_class' must be an integer code.")
    require_declared_level(
        metadata, variable, positive_class, parameter="positive_class"
    )


def encode_positive_class(series: pd.Series, positive_class: int) -> np.ndarray:
    """Compare the outcome's declared codes with the validated positive-class
    code without coercion."""
    # Nullable integer columns propagate NA through eq; a missing level is
    # never the positive class.
    return series.eq(positive_class).fillna(False).to_numpy(dtype=float, copy=False)
