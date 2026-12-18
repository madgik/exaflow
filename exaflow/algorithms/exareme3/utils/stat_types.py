"""Defensive checks that an algorithm received the variable type it expects.

The controller validates input slots against the algorithm specification before
an algorithm runs. These helpers repeat the check inside algorithms that
require binary or ordinal semantics, so a nominal variable is never silently
reinterpreted as binary or ordinal, even if the request validation is bypassed.
"""

from typing import Any
from typing import Dict
from typing import List

from exaflow.algorithms.exareme3.utils.metadata_enums import get_enum_codes
from exaflow.datatypes import StatType
from exaflow.datatypes import validate_enumeration_codes
from exaflow.worker_communication import BadUserInput


def require_stat_type(
    metadata: Dict[str, Dict[str, Any]],
    variable: str,
    expected: StatType,
    *,
    role: str,
) -> None:
    """Raise BadUserInput unless ``variable`` is declared with exactly ``expected``."""
    actual = (metadata.get(variable) or {}).get("type")
    if actual != expected:
        raise BadUserInput(
            f"The {role} '{variable}' has type '{_type_value(actual)}' but the "
            f"algorithm requires a '{expected.value}' variable. Variable types are "
            "matched exactly and are never converted."
        )
    if expected in (StatType.BINARY, StatType.ORDINAL):
        try:
            validate_enumeration_codes(expected, get_enum_codes(metadata, variable))
        except ValueError as exc:
            raise BadUserInput(f"The {role} '{variable}': {exc}") from exc


def declared_levels(metadata: Dict[str, Dict[str, Any]], variable: str) -> List[Any]:
    """Enumeration codes of ``variable`` in the order the data model declares them."""
    return list(get_enum_codes(metadata, variable))


def _type_value(stat_type: Any) -> str:
    return stat_type.value if isinstance(stat_type, StatType) else str(stat_type)


def require_declared_level(
    metadata: Dict[str, Dict[str, Any]],
    variable: str,
    level: Any,
    *,
    parameter: str,
) -> None:
    """Raise BadUserInput unless ``level`` is one of the levels declared for ``variable``."""
    levels = declared_levels(metadata, variable)
    if level not in levels:
        raise BadUserInput(
            f"Parameter '{parameter}' must be one of the levels declared for "
            f"'{variable}': {levels}. Got '{level}'."
        )
