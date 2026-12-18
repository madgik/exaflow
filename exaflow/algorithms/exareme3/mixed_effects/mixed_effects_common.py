from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd

from exaflow.datatypes import CATEGORICAL_STAT_TYPES
from exaflow.datatypes import StatType
from exaflow.datatypes import validate_enumeration_codes
from exaflow.worker_communication import BadUserInput


def normalize_grouping_vars(grouping_var: list[str]) -> list[str]:
    if not isinstance(grouping_var, list):
        raise BadUserInput("Parameter 'grouping_var' must be a list.")
    grouping_vars = grouping_var

    if not 1 <= len(grouping_vars) <= 2:
        raise BadUserInput(
            "Parameter 'grouping_var' must include one or two variables."
        )
    if any(not isinstance(var, str) or not var for var in grouping_vars):
        raise BadUserInput("Parameter 'grouping_var' must contain variable names.")
    if len(set(grouping_vars)) != len(grouping_vars):
        raise BadUserInput("Parameter 'grouping_var' must not contain duplicates.")
    return grouping_vars


def split_grouping_var(
    x_vars: Iterable[str],
    grouping_var: list[str],
    metadata: dict,
) -> tuple[list[str], list[str]]:
    x_vars = list(x_vars)
    grouping_vars = normalize_grouping_vars(grouping_var)
    missing = [var for var in grouping_vars if var not in x_vars]
    if missing:
        raise BadUserInput(
            "Parameter 'grouping_var' must match variables included in inputdata 'x'."
        )
    fixed_vars = [var for var in x_vars if var not in grouping_vars]
    if not fixed_vars:
        raise BadUserInput(
            "Inputdata 'Covariates and grouping variable' must include at least "
            "one fixed-effect covariate."
        )
    categorical_vars = [
        var for var in fixed_vars if metadata[var]["type"] in CATEGORICAL_STAT_TYPES
    ]
    numerical_vars = [
        var for var in fixed_vars if metadata[var]["type"] not in CATEGORICAL_STAT_TYPES
    ]
    return categorical_vars, numerical_vars


def get_group_ids(data, grouping_var: list[str]) -> np.ndarray:
    grouping_vars = normalize_grouping_vars(grouping_var)
    if len(grouping_vars) == 1:
        return data[grouping_vars[0]].astype(str).to_numpy(copy=False)

    group_frame = data[grouping_vars].astype(str)
    labels = group_frame.apply(
        lambda row: "".join(
            f"{len(var)}:{var}{len(row[var])}:{row[var]}" for var in grouping_vars
        ),
        axis=1,
    )
    return labels.to_numpy(copy=False)


def encode_ordinal_response(
    series, category_order: list[int]
) -> tuple[np.ndarray, list[int]]:
    if not isinstance(category_order, list) or len(category_order) < 2:
        raise BadUserInput(
            "Parameter 'category_order' must be a list with at least two "
            "ordered categories."
        )

    order = list(category_order)
    try:
        validate_enumeration_codes(StatType.ORDINAL, order)
    except ValueError as exc:
        raise BadUserInput(f"Invalid 'category_order': {exc}") from exc

    # Ordinal variables are integer coded; missing outcomes are not declared codes.
    if series.isna().any():
        raise BadUserInput(
            "Parameter 'category_order' does not cover all observed y "
            "categories: the outcome column contains missing values."
        )
    if not pd.api.types.is_integer_dtype(series.dtype):
        raise BadUserInput("Ordinal outcomes must contain integer codes.")
    observed = set(series.unique().tolist())
    allowed = set(order)
    if not observed.issubset(allowed):
        missing = sorted(observed - allowed)
        raise BadUserInput(
            "Parameter 'category_order' does not cover all observed y "
            f"categories: {missing}"
        )

    # Ordinal CDEs are already stored as zero-based ranks 0..K-1.
    return series.to_numpy(dtype=int, copy=False), order
