"""Metadata-aware selections for the derived missing-value steps."""

import math

from exaflow.algorithms.exareme3.utils.metadata_enums import get_enum_codes
from exaflow.worker_communication import BadUserInput


def selected_features(sources, metadata):
    categorical = [name for name in sources if metadata[name].get("is_categorical")]
    numerical = [name for name in sources if name not in categorical]
    return categorical, numerical


def validate_distinct_sources(sources):
    if len(set(sources)) != len(sources):
        raise BadUserInput("Select distinct source variables.")


def validate_sources(sources, metadata):
    validate_distinct_sources(sources)
    for source in sources:
        field = metadata[source]
        if field.get("sql_type") not in {"int", "real", "text"} or (
            not field.get("is_categorical") and field.get("sql_type") == "text"
        ):
            raise BadUserInput("Select numerical or categorical source variables.")


def approved_categories(names, metadata):
    categories = {}
    for name in names:
        codes = get_enum_codes(metadata, name)
        if not codes:
            raise BadUserInput(
                "Categorical imputation requires approved metadata enumerations."
            )
        sql_type = metadata[name]["sql_type"]
        try:
            values = [
                int(code)
                if sql_type == "int"
                else float(code)
                if sql_type == "real"
                else code
                for code in codes
            ]
        except (TypeError, ValueError, OverflowError) as exc:
            raise BadUserInput(
                "Categorical codes must match their declared metadata type."
            ) from exc
        if any(isinstance(v, float) and not math.isfinite(v) for v in values) or len(
            set(values)
        ) != len(values):
            raise BadUserInput(
                "Categorical metadata codes must be finite and distinct."
            )
        categories[name] = values
    return categories
