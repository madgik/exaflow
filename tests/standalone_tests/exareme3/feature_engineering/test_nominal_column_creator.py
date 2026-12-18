import numpy as np
import pandas as pd

from exaflow.algorithms.exareme3.feature_engineering.nominal_column_creator import (
    NominalColumnCreator,
)


def _creator(rules, *, default_enumeration=None):
    variables = []

    def collect(node):
        if isinstance(node, dict):
            id_ = node.get("id")
            if isinstance(id_, str) and id_ not in variables:
                variables.append(id_)
            for value in node.values():
                collect(value)
        elif isinstance(node, list):
            for item in node:
                collect(item)

    collect(rules)
    return NominalColumnCreator(
        variables=variables,
        params={
            "new_column_names": ["derived_cat"],
            "strategy": "filter_rules",
            "rules": rules,
            "default_enumeration": default_enumeration,
        },
    )


def test_nominal_column_creator_handles_nullable_int32_with_na():
    data = pd.DataFrame(
        {
            "code": pd.Series([1, pd.NA, 2, 3], dtype="Int32"),
            "score": [10.0, 20.0, 30.0, 40.0],
        }
    )
    step = _creator(
        {
            "group_one": {
                "condition": "AND",
                "rules": [{"id": "code", "operator": "equal", "value": 1}],
            },
            "group_high": {
                "condition": "OR",
                "rules": [
                    {"id": "code", "operator": "in", "value": [2, 3]},
                ],
            },
            "group_missing": {
                "condition": "AND",
                "rules": [{"id": "code", "operator": "is_null", "value": None}],
            },
        },
        default_enumeration="other",
    )

    transformed = step.transform_data(data=data.copy())

    assert transformed["derived_cat"].dtype == "Int64"
    assert transformed["derived_cat"].tolist() == [1, 3, 2, 2]


def test_nominal_column_creator_not_equal_and_not_in_on_nullable_int32():
    data = pd.DataFrame({"code": pd.Series([1, pd.NA, 2, 3], dtype="Int32")})

    not_eq_step = _creator(
        {
            "other": {
                "condition": "AND",
                "rules": [{"id": "code", "operator": "not_equal", "value": 1}],
            }
        },
        default_enumeration="fallback",
    )
    not_eq_out = not_eq_step.transform_data(data=data.copy())
    assert not_eq_out["derived_cat"].tolist() == [2, 2, 1, 1]

    is_not_null_step = _creator(
        {
            "present": {
                "condition": "AND",
                "rules": [{"id": "code", "operator": "is_not_null", "value": None}],
            }
        },
        default_enumeration="fallback",
    )
    is_not_null_out = is_not_null_step.transform_data(data=data.copy())
    assert is_not_null_out["derived_cat"].tolist() == [1, 2, 1, 1]

    not_in_step = _creator(
        {
            "outside": {
                "condition": "AND",
                "rules": [{"id": "code", "operator": "not_in", "value": [1, 2]}],
            }
        },
        default_enumeration="fallback",
    )
    not_in_out = not_in_step.transform_data(data=data.copy())
    assert not_in_out["derived_cat"].tolist() == [2, 2, 2, 1]

    not_between_step = _creator(
        {
            "outside": {
                "condition": "AND",
                "rules": [{"id": "code", "operator": "not_between", "value": [1, 2]}],
            }
        },
        default_enumeration="fallback",
    )
    not_between_out = not_between_step.transform_data(data=data.copy())
    assert not_between_out["derived_cat"].tolist() == [2, 2, 2, 1]


def test_nominal_column_creator_not_equal_excludes_nulls_across_dtypes():
    data = pd.DataFrame(
        {
            "code": pd.Series([1, pd.NA, 2], dtype="Int32"),
            "text": pd.Series(["a", None, "b"], dtype=object),
            "score": pd.Series([1.0, np.nan, 2.0], dtype="float64"),
        }
    )

    for col, val in [("code", 1), ("text", "a"), ("score", 1.0)]:
        step = _creator(
            {
                "other": {
                    "condition": "AND",
                    "rules": [{"id": col, "operator": "not_equal", "value": val}],
                }
            },
            default_enumeration="fallback",
        )
        out = step.transform_data(data=data.copy())
        assert out["derived_cat"].tolist() == [2, 2, 1]
