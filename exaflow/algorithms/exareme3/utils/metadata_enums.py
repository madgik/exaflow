from copy import deepcopy
from typing import Any
from typing import Dict
from typing import List

from exaflow.datatypes import CATEGORICAL_STAT_TYPES


def add_ordered_enums(metadata: Dict[str, Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    """
    Attach the declared enum codes next to categorical metadata entries. JSON
    transport stringifies dict keys, so the code list (which keeps its native
    int types in a JSON array) lets the worker restore integer keys and order.
    """
    metadata_copy = deepcopy(metadata)
    for field in metadata_copy.values():
        if not isinstance(field, dict):
            continue
        enums = field.get("enumerations")
        if field.get("type") in CATEGORICAL_STAT_TYPES and isinstance(enums, dict):
            field["ordered_enums"] = list(enums.keys())
    return metadata_copy


def enforce_enum_order(
    metadata: Dict[str, Dict[str, Any]],
) -> Dict[str, Dict[str, Any]]:
    """
    Rebuild enumerations dicts using ordered_enums and remove the helper field.
    """
    metadata_copy = deepcopy(metadata)
    for field in metadata_copy.values():
        if not isinstance(field, dict):
            continue
        enums = field.get("enumerations")
        ordered = field.get("ordered_enums")
        if isinstance(enums, dict) and isinstance(ordered, list):
            # JSON transport stringifies the enum dict keys while the ordered
            # code list keeps the original int types; look up either form.
            field["enumerations"] = {
                code: enums[code if code in enums else str(code)]
                for code in ordered
                if code in enums or str(code) in enums
            }
            field.pop("ordered_enums", None)
    return metadata_copy


def get_enum_codes(metadata: Dict[str, Dict[str, Any]], variable: str) -> List[Any]:
    enums = metadata.get(variable, {}).get("enumerations") or {}
    if isinstance(enums, dict):
        return list(enums.keys())
    return list(enums)
