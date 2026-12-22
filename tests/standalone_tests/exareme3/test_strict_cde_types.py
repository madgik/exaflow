"""Binary and ordinal slots match StatType one-to-one; nominal is never converted."""

from unittest.mock import Mock

import pandas as pd
import pytest

from exaflow import exareme3_algorithm_classes
from exaflow.algorithms.exareme3.mixed_effects.glmm_ordinal import GLMMOrdinal
from exaflow.algorithms.exareme3.mixed_effects.mixed_effects_common import (
    encode_ordinal_response,
)
from exaflow.algorithms.exareme3.utils.stat_types import declared_levels
from exaflow.algorithms.exareme3.utils.stat_types import require_declared_level
from exaflow.algorithms.exareme3.utils.stat_types import require_stat_type
from exaflow.algorithms.specifications import ParameterEnumType
from exaflow.algorithms.specifications import ParameterType
from exaflow.datatypes import DType
from exaflow.datatypes import StatType
from exaflow.datatypes import is_integer_code
from exaflow.worker_communication import BadUserInput

BINARY = [StatType.BINARY]
ORDINAL = [StatType.ORDINAL]


def _cde(cde_type, levels):
    return {
        "type": cde_type,
        "enumerations": {level: str(level) for level in levels},
    }


def _metadata(**overrides):
    metadata = {
        "outcome": _cde("binary", [0, 1]),
        "nominal2": _cde("nominal", [1, 2]),
        "nominal3": _cde("nominal", [1, 2, 3]),
        "grade": _cde("ordinal", [0, 1, 2]),
        "bad_binary": _cde("binary", [0, 1, 2]),
        "age": {"type": "continuous"},
        "site": _cde("nominal", [1, 2]),
    }
    metadata.update(overrides)
    return metadata


def _algorithm(name, *, x, y, parameters, metadata=None):
    engine = Mock()
    algorithm = exareme3_algorithm_classes[name](
        engine=engine,
        logger=Mock(),
        inputdata=Mock(),
        x=x,
        y=y,
        metadata=metadata or _metadata(),
        parameters=parameters,
    )
    return algorithm, engine


@pytest.mark.parametrize(
    "name", ["glmm_binary", "logistic_regression", "logistic_regression_cv"]
)
def test_binary_outcome_specification(name):
    spec = exareme3_algorithm_classes[name].get_specification()
    assert spec.y.types == BINARY
    positive = spec.parameters["positive_class"]
    assert positive.required and positive.default is None
    assert positive.types == [ParameterType.INT]


def test_fisher_exact_only_accepts_binary_variables():
    spec = exareme3_algorithm_classes["fisher_exact"].get_specification()
    assert spec.x.types == BINARY
    assert spec.y.types == BINARY
    for slot in ("x", "y"):
        parameter = spec.parameters[f"positive_class_{slot}"]
        assert parameter.required and parameter.default is None
        assert parameter.types == [ParameterType.INT]
        assert parameter.enums.type == ParameterEnumType.INPUT_VAR_CDE_ENUMS
        assert parameter.enums.source == [slot]


def test_ordinal_response_preserves_ranks_when_local_levels_are_absent():
    grades = pd.Series([2, 0, 2], dtype="Int32")
    encoded, order = encode_ordinal_response(grades, [0, 1, 2])
    assert encoded.tolist() == [2, 0, 2]
    assert order == [0, 1, 2]
    assert grades.tolist() == [2, 0, 2]


@pytest.mark.parametrize("order", [[1, 0], [0, 2]])
def test_ordinal_response_rejects_reordered_or_sparse_codes(order):
    with pytest.raises(BadUserInput, match="category_order"):
        encode_ordinal_response(pd.Series(order), order)


@pytest.mark.parametrize("values", [[True, True], [0.0, 1.0]])
def test_ordinal_response_rejects_non_integer_codes(values):
    with pytest.raises(BadUserInput, match="integer codes"):
        encode_ordinal_response(pd.Series(values), [0, 1])


def test_glmm_ordinal_only_accepts_ordinal_outcome():
    spec = GLMMOrdinal.get_specification()
    assert spec.y.types == ORDINAL
    assert spec.parameters["category_order"].required is False


@pytest.mark.parametrize("name", ["cox_regression_classical", "cox_regression_stacked"])
def test_cox_event_variable_parameter_uses_text_type(name):
    spec = exareme3_algorithm_classes[name].get_specification()
    assert spec.parameters["event_var"].types == [ParameterType.TEXT]


@pytest.mark.parametrize(
    "name, x, parameters",
    [
        ("logistic_regression", ["age"], {"positive_class": 1}),
        ("logistic_regression_cv", ["age"], {"positive_class": 1, "n_splits": 3}),
        (
            "glmm_binary",
            ["age", "site"],
            {"positive_class": 1, "grouping_var": ["site"]},
        ),
    ],
)
@pytest.mark.parametrize("outcome", ["nominal2", "nominal3", "grade", "age"])
def test_binary_outcome_algorithms_reject_other_types_at_runtime(
    name, x, parameters, outcome
):
    algorithm, engine = _algorithm(name, x=x, y=[outcome], parameters=parameters)

    with pytest.raises(BadUserInput, match="requires a 'binary' variable"):
        algorithm.run()

    engine.run_udf.assert_not_called()


def test_binary_outcome_with_wrong_number_of_levels_is_rejected():
    algorithm, engine = _algorithm(
        "logistic_regression",
        x=["age"],
        y=["bad_binary"],
        parameters={"positive_class": 1},
    )

    with pytest.raises(BadUserInput, match="codes 0 and 1 in that order"):
        algorithm.run()

    engine.run_udf.assert_not_called()


@pytest.mark.parametrize("name", ["logistic_regression", "glmm_binary"])
def test_positive_class_must_be_a_declared_level_of_the_binary_outcome(name):
    parameters = {"positive_class": 9, "grouping_var": ["site"]}
    algorithm, engine = _algorithm(
        name, x=["age", "site"], y=["outcome"], parameters=parameters
    )

    with pytest.raises(BadUserInput, match="positive_class"):
        algorithm.run()

    engine.run_udf.assert_not_called()


@pytest.mark.parametrize("name", ["cox_regression_classical", "cox_regression_stacked"])
def test_cox_positive_class_is_required_like_logistic_regression(name):
    cox = exareme3_algorithm_classes[name].get_specification().parameters
    logistic = (
        exareme3_algorithm_classes["logistic_regression"].get_specification().parameters
    )
    assert cox["positive_class"].required is True
    assert cox["positive_class"].required == logistic["positive_class"].required
    assert cox["positive_class"].types == logistic["positive_class"].types


@pytest.mark.parametrize("name", ["cox_regression_classical", "cox_regression_stacked"])
@pytest.mark.parametrize("positive_class", [9, "1", None])
def test_cox_positive_class_must_be_a_declared_level_of_the_event_variable(
    name, positive_class
):
    algorithm, engine = _algorithm(
        name,
        x=["outcome", "age"],
        y=["age"],
        parameters={"event_var": "outcome", "positive_class": positive_class},
    )

    with pytest.raises(BadUserInput, match="positive_class"):
        algorithm.run()

    engine.run_udf.assert_not_called()


@pytest.mark.parametrize("name", ["cox_regression_classical", "cox_regression_stacked"])
@pytest.mark.parametrize("event_var", ["nominal2", "nominal3", "grade"])
def test_cox_rejects_non_binary_event_variable_at_runtime(name, event_var):
    algorithm, engine = _algorithm(
        name,
        x=[event_var, "age"],
        y=["age"],
        parameters={"event_var": event_var, "positive_class": 1},
    )

    with pytest.raises(BadUserInput, match="event variable"):
        algorithm.run()

    engine.run_udf.assert_not_called()


@pytest.mark.parametrize("parameter", ["positive_class_x", "positive_class_y"])
@pytest.mark.parametrize("invalid", [None, "1", True, 1.0, 2])
def test_fisher_rejects_invalid_positive_class_before_dispatch(parameter, invalid):
    parameters = {"positive_class_x": 0, "positive_class_y": 1}
    parameters[parameter] = invalid
    algorithm, engine = _algorithm(
        "fisher_exact",
        x=["factor"],
        y=["outcome"],
        parameters=parameters,
        metadata=_metadata(factor=_cde("binary", [0, 1])),
    )
    with pytest.raises(BadUserInput, match=parameter):
        algorithm.run()
    engine.run_udf.assert_not_called()


@pytest.mark.parametrize(
    "x_var, y_var", [("nominal2", "outcome"), ("outcome", "nominal2")]
)
def test_fisher_exact_rejects_nominal_variables_at_runtime(x_var, y_var):
    algorithm, engine = _algorithm(
        "fisher_exact",
        x=[x_var],
        y=[y_var],
        parameters={"positive_class_x": 1, "positive_class_y": 1},
    )

    with pytest.raises(BadUserInput, match="requires a 'binary' variable"):
        algorithm.run()

    engine.run_udf.assert_not_called()


@pytest.mark.parametrize("outcome", ["nominal2", "nominal3", "outcome", "age"])
def test_glmm_ordinal_rejects_non_ordinal_outcome_at_runtime(outcome):
    algorithm, engine = _algorithm(
        "glmm_ordinal",
        x=["age", "site"],
        y=[outcome],
        parameters={
            "grouping_var": ["site"],
            "category_order": [0, 1, 2],
        },
    )

    with pytest.raises(BadUserInput, match="requires a 'ordinal' variable"):
        algorithm.run()

    engine.run_udf.assert_not_called()


def _glmm_ordinal(parameters):
    algorithm, _ = _algorithm(
        "glmm_ordinal", x=["age", "site"], y=["grade"], parameters=parameters
    )
    return algorithm


def test_glmm_ordinal_defaults_category_order_to_the_declared_order():
    assert _glmm_ordinal({})._resolve_category_order("grade") == [0, 1, 2]


def test_glmm_ordinal_accepts_category_order_equal_to_the_declared_order():
    algorithm = _glmm_ordinal({"category_order": [0, 1, 2]})

    assert algorithm._resolve_category_order("grade") == [0, 1, 2]


@pytest.mark.parametrize(
    "category_order",
    [[2, 1, 0], [0, 2], [0, 1, 2, 3]],
)
def test_glmm_ordinal_rejects_category_order_that_differs_from_the_declared_order(
    category_order,
):
    algorithm = _glmm_ordinal({"category_order": category_order})

    with pytest.raises(BadUserInput, match="cannot be overridden"):
        algorithm._resolve_category_order("grade")


def test_require_stat_type_accepts_exact_type_only():
    metadata = _metadata()

    require_stat_type(metadata, "outcome", StatType.BINARY, role="outcome")
    require_stat_type(metadata, "grade", StatType.ORDINAL, role="outcome")
    for variable in ("nominal2", "grade", "age"):
        with pytest.raises(BadUserInput, match=f"'{variable}'"):
            require_stat_type(metadata, variable, StatType.BINARY, role="outcome")
    with pytest.raises(BadUserInput, match="'outcome'"):
        require_stat_type(metadata, "outcome", StatType.ORDINAL, role="outcome")
    with pytest.raises(BadUserInput, match="'missing'"):
        require_stat_type(metadata, "missing", StatType.BINARY, role="outcome")


def test_require_stat_type_rejects_invalid_binary_and_ordinal_contracts():
    metadata = _metadata(
        reversed_binary=_cde("binary", [1, 0]),
        gapped_ordinal=_cde("ordinal", [0, 2]),
        one_based_ordinal=_cde("ordinal", [1, 2, 3]),
        reversed_ordinal=_cde("ordinal", [1, 0]),
        single_ordinal=_cde("ordinal", [0]),
    )
    with pytest.raises(BadUserInput, match="codes 0 and 1 in that order"):
        require_stat_type(metadata, "reversed_binary", StatType.BINARY, role="outcome")
    for bad_ordinal in (
        "gapped_ordinal",
        "one_based_ordinal",
        "reversed_ordinal",
        "single_ordinal",
    ):
        with pytest.raises(BadUserInput, match="contiguous codes 0..K-1"):
            require_stat_type(metadata, bad_ordinal, StatType.ORDINAL, role="outcome")


def test_declared_levels_follow_the_declared_order():
    assert declared_levels(_metadata(), "grade") == [0, 1, 2]


def test_require_declared_level_compares_codes_natively():
    metadata = _metadata(flag=_cde("binary", [0, 1]))

    require_declared_level(metadata, "flag", 1, parameter="positive_class")
    with pytest.raises(BadUserInput, match="positive_class"):
        require_declared_level(metadata, "flag", 2, parameter="positive_class")
    # Text values are rejected against integer-coded CDEs.
    with pytest.raises(BadUserInput, match="positive_class"):
        require_declared_level(metadata, "flag", "1", parameter="positive_class")


@pytest.mark.parametrize("invalid_type", [None, "integer"])
def test_storage_type_rejects_unknown_cde_types(invalid_type):
    with pytest.raises(ValueError):
        DType.from_cde(invalid_type)


def test_integer_codes_must_be_canonical():
    assert is_integer_code(1)
    assert is_integer_code(2)
    assert not is_integer_code("01")
    assert not is_integer_code(" 2 ")
    assert not is_integer_code("+1")
    assert not is_integer_code(True)
    assert not is_integer_code(False)
