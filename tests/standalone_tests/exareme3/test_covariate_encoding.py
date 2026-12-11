"""Covariates are coded by CDE type: binary 0/1, ordinal code-1, nominal one-hot."""

import numpy as np
import pandas as pd
import pytest

from exaflow.algorithms.exareme3.utils.covariate_encoding import (
    build_covariate_transformer,
)
from exaflow.algorithms.fedloom.exceptions import FedValueError
from exaflow.datatypes import CDEType
from exaflow.worker_communication import BadUserInput


class _UnionClient:
    def union(self, values):
        return sorted(set(values))


def _cde(cde_type, levels):
    return {"type": cde_type, "enumerations": {level: str(level) for level in levels}}


METADATA = {
    "sex": _cde("binary", [0, 1]),
    "grade": _cde("ordinal", [1, 2, 3]),
    # Nominal codes stay unordered in metadata and sort numerically in one-hot.
    "site": _cde("nominal", [2, 1, 3]),
    "pair": _cde("nominal", [1, 2]),
    "derived_text": _cde("nominal", ["x", "y"]),
    "age": {"type": "continuous"},
    "odd_binary": _cde("binary", [0, 1, 2]),
    "reversed_binary": _cde("binary", [1, 0]),
    "lonely_ordinal": _cde("ordinal", [1]),
    "gapped_ordinal": _cde("ordinal", [1, 3]),
    "zero_ordinal": _cde("ordinal", [0, 1, 2]),
    "reversed_ordinal": _cde("ordinal", [2, 1]),
}


def _data():
    return pd.DataFrame(
        {
            "sex": pd.Series([1, 0, 1, 0], dtype="Int32"),
            "grade": pd.Series([3, 1, 2, 1], dtype="Int32"),
            "site": pd.Series([1, 2, 3, 1], dtype="Int32"),
            "pair": pd.Series([2, 1, 1, 2], dtype="Int32"),
            "derived_text": ["y", "x", "x", "y"],
            "age": [50.0, 60.0, 70.0, 80.0],
        }
    )


def _encode(categorical_vars, numerical_vars=(), data=None):
    data = _data() if data is None else data
    transformer = build_covariate_transformer(categorical_vars, METADATA)
    transformer.fit(
        agg_client=_UnionClient(),
        data=data,
        categorical_vars=list(categorical_vars),
        numerical_vars=list(numerical_vars),
    )
    X = transformer.transform(
        data,
        categorical_vars=list(categorical_vars),
        numerical_vars=list(numerical_vars),
    )
    names = transformer.get_feature_names_out(
        categorical_vars=list(categorical_vars),
        numerical_vars=list(numerical_vars),
    )
    return X, names


def test_binary_is_a_single_zero_one_column_from_integer_codes():
    X, names = _encode(["sex"])
    assert names == ["sex[1]"]
    assert X.shape == (4, 1)
    np.testing.assert_array_equal(X[:, 0], [1, 0, 1, 0])


def test_ordinal_is_one_integer_column_coded_from_zero():
    X, names = _encode(["grade"])
    assert names == ["grade"]
    assert X.shape == (4, 1)
    # Declared codes 1, 2, 3 map directly to code - 1 -> [2, 0, 1, 0].
    np.testing.assert_array_equal(X[:, 0], [2, 0, 1, 0])


def test_nominal_is_still_one_hot_with_first_sorted_level_as_reference():
    X, names = _encode(["site"])
    assert names == ["site[2]", "site[3]"]
    np.testing.assert_array_equal(X, [[0, 0], [1, 0], [0, 1], [0, 0]])


def test_two_level_nominal_is_one_hot_not_binary_coded():
    X, names = _encode(["pair"])
    assert names == ["pair[2]"]
    np.testing.assert_array_equal(X[:, 0], [1, 0, 0, 1])


def test_derived_text_nominal_remains_one_hot_text():
    X, names = _encode(["derived_text"])
    assert names == ["derived_text[y]"]
    np.testing.assert_array_equal(X[:, 0], [1, 0, 0, 1])


def test_mixed_covariates_layout_is_nominal_binary_ordinal_numerical():
    X, names = _encode(["grade", "sex", "site"], ["age"])
    assert names == ["site[2]", "site[3]", "sex[1]", "grade", "age"]
    assert X.shape == (4, 5)
    np.testing.assert_array_equal(X[:, 2], [1, 0, 1, 0])
    np.testing.assert_array_equal(X[:, 3], [2, 0, 1, 0])
    np.testing.assert_array_equal(X[:, 4], [50, 60, 70, 80])


def test_only_numerical_covariates_pass_through():
    X, names = _encode([], ["age"])
    assert names == ["age"]
    np.testing.assert_array_equal(X[:, 0], [50, 60, 70, 80])


def test_undeclared_or_non_integer_level_raises():
    data = _data()
    data.loc[0, "grade"] = 9
    with pytest.raises(FedValueError, match="Unknown categories.*'grade'"):
        _encode(["grade"], data=data)
    data = _data()
    data.loc[1, "sex"] = 2
    with pytest.raises(FedValueError, match="Unknown categories.*'sex'"):
        _encode(["sex"], data=data)
    data = pd.DataFrame({"sex": ["1", "0"]})
    with pytest.raises(FedValueError, match="Unknown categories.*'sex'"):
        _encode(["sex"], data=data)
    data = pd.DataFrame({"sex": [True, False]})
    with pytest.raises(FedValueError, match="Unknown categories.*'sex'"):
        _encode(["sex"], data=data)


def test_missing_value_raises_instead_of_being_coded():
    data = _data()
    data.loc[2, "sex"] = pd.NA
    with pytest.raises(FedValueError, match="Unknown categories.*'sex'"):
        _encode(["sex"], data=data)
    data = _data()
    data.loc[2, "grade"] = pd.NA
    with pytest.raises(FedValueError, match="Unknown categories.*'grade'"):
        _encode(["grade"], data=data)


def test_binary_must_declare_zero_and_one_in_order():
    with pytest.raises(BadUserInput, match="codes 0 and 1 in that order"):
        build_covariate_transformer(["odd_binary"], METADATA)
    with pytest.raises(BadUserInput, match="codes 0 and 1 in that order"):
        build_covariate_transformer(["reversed_binary"], METADATA)


@pytest.mark.parametrize(
    "bad_ordinal",
    ["lonely_ordinal", "gapped_ordinal", "zero_ordinal", "reversed_ordinal"],
)
def test_ordinal_must_declare_contiguous_one_to_k(bad_ordinal):
    with pytest.raises(BadUserInput, match="contiguous codes 1..K"):
        build_covariate_transformer([bad_ordinal], METADATA)


def test_non_categorical_variable_is_rejected():
    with pytest.raises(BadUserInput, match="not categorical"):
        build_covariate_transformer(["age"], METADATA)


def test_non_categorical_error_shows_the_plain_type_value():
    with pytest.raises(BadUserInput, match="has type 'continuous'"):
        build_covariate_transformer(["age"], {"age": {"type": CDEType.CONTINUOUS}})


def test_reference_design_matrix_used_to_generate_fixtures_matches_the_algorithms():
    from tests.testcase_generators.design_matrix import coded_design_matrix

    data = _data()
    cdes = [
        {
            "code": code,
            "type": cde["type"],
            "enumerations": [{"code": level} for level in cde.get("enumerations", [])],
        }
        for code, cde in METADATA.items()
    ]
    categorical = ["grade", "sex", "site", "pair"]
    X, names = _encode(categorical, ["age"])
    reference = coded_design_matrix(data[categorical + ["age"]], cdes)
    assert list(reference.columns) == names
    np.testing.assert_array_equal(reference.to_numpy(), X)


@pytest.mark.parametrize("variable, value", [("sex", 1), ("grade", 2)])
def test_covariate_with_a_single_observed_value_stops_the_analysis(variable, value):
    data = _data()
    data[variable] = value
    with pytest.raises(BadUserInput) as error:
        _encode([variable], data=data)
    assert str(error.value) == (
        f"Covariate '{variable}' has only one observed value ({value}) after "
        "filtering; it cannot be estimated. Remove it or change the filters."
    )


def test_observed_variation_check_can_be_disabled_for_cv_folds():
    data = _data()
    data["sex"] = 1
    with pytest.raises(BadUserInput, match="only one observed value"):
        build_covariate_transformer(["sex"], METADATA).fit(
            agg_client=_UnionClient(),
            data=data,
            categorical_vars=["sex"],
            numerical_vars=[],
        )

    transformer = build_covariate_transformer(
        ["sex"], METADATA, check_observed_variation=False
    )
    transformer.fit(
        agg_client=_UnionClient(),
        data=data,
        categorical_vars=["sex"],
        numerical_vars=[],
    )
    X = transformer.transform(data, categorical_vars=["sex"], numerical_vars=[])
    np.testing.assert_array_equal(X[:, 0], [1, 1, 1, 1])


def test_covariate_without_observed_values_stops_the_analysis():
    data = _data()
    data["sex"] = pd.Series([pd.NA] * len(data), dtype="Int32")
    with pytest.raises(BadUserInput, match="'sex' has no observed values"):
        _encode(["sex"], data=data)


class _TwoWorkerClient:
    """Pretends another worker observed the level this worker does not see."""

    def __init__(self, other_values):
        self._other = other_values

    def union(self, values):
        return sorted(set(values) | set(self._other))


def test_observed_values_are_united_across_workers():
    data = _data()
    data["sex"] = 1
    transformer = build_covariate_transformer(["sex"], METADATA)
    transformer.fit(
        agg_client=_TwoWorkerClient([0]),
        data=data,
        categorical_vars=["sex"],
        numerical_vars=[],
    )
    assert transformer.get_feature_names_out(
        categorical_vars=["sex"], numerical_vars=[]
    ) == ["sex[1]"]


def test_nominal_covariate_with_a_single_value_is_not_rejected():
    data = _data()
    data["site"] = 1
    X, names = _encode(["site"], data=data)
    assert names == []
