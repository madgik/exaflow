import pandas as pd
import pytest

from exaflow.algorithms.exareme3.missing_values.missing_values_handler import (
    MissingValuesHandler,
)
from exaflow.algorithms.exareme3.missing_values.missing_values_handler import (
    MissingValueStrategy,
)
from exaflow.algorithms.utils.inputdata_utils import Inputdata
from exaflow.worker_communication import BadUserInput
from exaflow.worker_communication import InsufficientDataError


def _make_handler(params):
    return MissingValuesHandler(params=params)


def _validate(handler):
    handler.validate_params(
        inputdata=Inputdata(
            data_model="dm:0.1",
            datasets=[1],
            variables=["x1", "x2", "x3", "x_cat", "y1"],
        ),
        metadata={
            "x1": {"type": "continuous"},
            "x2": {"type": "continuous"},
            "x3": {"type": "continuous"},
            "x_cat": {
                "type": "nominal",
                "enumerations": {1: "Category A", 2: "Category B"},
            },
            "y1": {"type": "continuous"},
        },
    )


def test_get_specification_has_expected_shape():
    spec = MissingValuesHandler.get_specification()

    assert spec.name == "missing_values_handler"
    assert spec.enabled is True
    assert set(spec.parameters.keys()) == {"strategies", "fill_values"}
    assert spec.parameters["strategies"].required is True
    assert spec.parameters["strategies"].dict_values_enums.source == [
        MissingValueStrategy.DROP.value,
        MissingValueStrategy.MEAN.value,
        MissingValueStrategy.MEDIAN.value,
        MissingValueStrategy.MOST_FREQUENT.value,
        MissingValueStrategy.CONSTANT.value,
    ]


def test_validate_params_accepts_per_variable_strategies():
    handler = _make_handler(
        params={
            "strategies": {
                "x1": MissingValueStrategy.MEAN.value,
                "x_cat": MissingValueStrategy.MOST_FREQUENT.value,
                "y1": MissingValueStrategy.CONSTANT.value,
            },
            "fill_values": {"y1": 0},
        }
    )

    _validate(handler)


def test_validate_params_rejects_unknown_strategy():
    handler = _make_handler(params={"strategies": {"x1": "unknown"}})

    with pytest.raises(BadUserInput, match="Invalid per-variable strategy"):
        _validate(handler)


def test_validate_params_rejects_unknown_variable_in_strategies():
    handler = _make_handler(
        params={"strategies": {"unknown_var": MissingValueStrategy.MEAN.value}}
    )

    with pytest.raises(
        BadUserInput, match="variables not present in inputdata.variables"
    ):
        _validate(handler)


def test_validate_params_rejects_mean_for_categorical_variable():
    handler = _make_handler(
        params={
            "strategies": {"x_cat": MissingValueStrategy.MEAN.value},
        }
    )

    with pytest.raises(BadUserInput, match="can only be used for numerical variables"):
        _validate(handler)


def test_validate_params_rejects_fill_values_for_non_constant_variable():
    handler = _make_handler(
        params={
            "strategies": {"x1": MissingValueStrategy.MEAN.value},
            "fill_values": {"x1": 0},
        }
    )

    with pytest.raises(
        BadUserInput, match="can only be provided when strategy is 'constant'"
    ):
        _validate(handler)


@pytest.mark.parametrize("fill_value", [0, False, "", 1.5])
def test_validate_params_accepts_constant_strategy_with_falsy_fill_values(fill_value):
    handler = _make_handler(
        params={
            "strategies": {"x1": MissingValueStrategy.CONSTANT.value},
            "fill_values": {"x1": fill_value},
        }
    )

    _validate(handler)


def test_validate_params_rejects_non_scalar_fill_values():
    handler = _make_handler(
        params={
            "strategies": {"x1": MissingValueStrategy.CONSTANT.value},
            "fill_values": {"x1": {"nested": 1}},
        }
    )

    with pytest.raises(BadUserInput, match="should be a scalar"):
        _validate(handler)


def test_validate_params_rejects_fill_values_outside_categorical_enums():
    handler = _make_handler(
        params={
            "strategies": {"x_cat": MissingValueStrategy.CONSTANT.value},
            "fill_values": {"x_cat": 99},
        }
    )

    with pytest.raises(BadUserInput, match="categorical enum codes"):
        _validate(handler)


def test_validate_params_requires_fill_value_for_categorical_constant():
    handler = _make_handler(
        params={
            "strategies": {"x_cat": MissingValueStrategy.CONSTANT.value},
        }
    )

    with pytest.raises(BadUserInput, match="requires 'fill_values\\[x_cat\\]'"):
        _validate(handler)


def test_validate_params_accepts_fill_value_within_categorical_enums():
    handler = _make_handler(
        params={
            "strategies": {"x_cat": MissingValueStrategy.CONSTANT.value},
            "fill_values": {"x_cat": 1},
        }
    )

    _validate(handler)


def test_categorical_fill_value_accepts_integer_code():
    metadata = {"x_cat": {"type": "binary", "enumerations": {0: "No", 1: "Yes"}}}
    inputdata = Inputdata(data_model="dm:0.1", datasets=[1], variables=["x_cat"])

    def handler_for(fill_value):
        return _make_handler(
            params={
                "strategies": {"x_cat": MissingValueStrategy.CONSTANT.value},
                "fill_values": {"x_cat": fill_value},
            }
        )

    fill_value = 1
    handler_for(fill_value).validate_params(inputdata=inputdata, metadata=metadata)
    filled = handler_for(fill_value).transform_data(
        data=pd.DataFrame({"x_cat": pd.array([0, None], dtype="Int64")})
    )
    assert filled["x_cat"].tolist() == [0, 1]
    assert pd.api.types.is_integer_dtype(filled["x_cat"])

    for fill_value, error in (
        (True, "integer or text categorical enum code"),
        ("1", "categorical enum codes"),
        (7, "categorical enum codes"),
    ):
        with pytest.raises(BadUserInput, match=error):
            handler_for(fill_value).validate_params(
                inputdata=inputdata, metadata=metadata
            )


def test_categorical_fill_value_accepts_text_code_for_derived_variable():
    metadata = {
        "x_cat": {
            "type": "nominal",
            "enumerations": {"A": "Category A", "B": "Category B"},
        }
    }
    inputdata = Inputdata(data_model="dm:0.1", datasets=[1], variables=["x_cat"])

    handler = _make_handler(
        params={
            "strategies": {"x_cat": MissingValueStrategy.CONSTANT.value},
            "fill_values": {"x_cat": "A"},
        }
    )
    handler.validate_params(inputdata=inputdata, metadata=metadata)
    filled = handler.transform_data(data=pd.DataFrame({"x_cat": ["B", None]}))
    assert filled["x_cat"].tolist() == ["B", "A"]

    with pytest.raises(BadUserInput, match="categorical enum codes"):
        _make_handler(
            params={
                "strategies": {"x_cat": MissingValueStrategy.CONSTANT.value},
                "fill_values": {"x_cat": 1},
            }
        ).validate_params(inputdata=inputdata, metadata=metadata)


def test_transform_variables_returns_identity():
    handler = _make_handler(
        params={"strategies": {"x1": MissingValueStrategy.DROP.value}}
    )

    transformed_variables = handler.transform_variables(
        variables=["x1", "x2", "y1"],
    )

    assert transformed_variables == ["x1", "x2", "y1"]


def test_transform_metadata_returns_copy():
    metadata = {"x1": {"type": "continuous"}}
    handler = _make_handler(
        params={"strategies": {"x1": MissingValueStrategy.DROP.value}}
    )

    transformed = handler.transform_metadata(metadata=metadata)
    transformed["x1"]["type"] = "nominal"

    assert metadata["x1"]["type"] == "continuous"


@pytest.mark.parametrize(
    "strategy",
    [
        MissingValueStrategy.MEAN.value,
        MissingValueStrategy.MEDIAN.value,
    ],
)
def test_transform_metadata_promotes_int_to_real_for_float_imputation(strategy):
    metadata = {
        "x1": {"type": "discrete"},
        "x2": {"type": "continuous"},
    }
    handler = _make_handler(params={"strategies": {"x1": strategy}})

    transformed = handler.transform_metadata(metadata=metadata)

    assert transformed["x1"]["type"] == "continuous"
    assert transformed["x2"]["type"] == "continuous"
    assert metadata["x1"]["type"] == "discrete"


def test_transform_metadata_keeps_int_for_most_frequent_imputation():
    metadata = {"x1": {"type": "discrete"}}
    handler = _make_handler(
        params={"strategies": {"x1": MissingValueStrategy.MOST_FREQUENT.value}}
    )

    transformed = handler.transform_metadata(metadata=metadata)

    assert transformed["x1"]["type"] == "discrete"


def test_transform_data_and_metadata_promotes_float_constant_fill_to_real():
    data = pd.DataFrame({"x1": [1, None, 3]})
    metadata = {"x1": {"type": "discrete"}}
    handler = _make_handler(
        params={
            "strategies": {"x1": MissingValueStrategy.CONSTANT.value},
            "fill_values": {"x1": 1.5},
        }
    )

    transformed, transformed_metadata = handler.transform_data_and_metadata(
        data=data,
        metadata=metadata,
    )

    assert transformed["x1"].tolist() == [1.0, 1.5, 3.0]
    assert transformed_metadata["x1"]["type"] == "continuous"
    assert metadata["x1"]["type"] == "discrete"


def test_transform_metadata_keeps_int_for_integer_constant_fill():
    metadata = {"x1": {"type": "discrete"}}
    handler = _make_handler(
        params={
            "strategies": {"x1": MissingValueStrategy.CONSTANT.value},
            "fill_values": {"x1": 0},
        }
    )

    transformed = handler.transform_metadata(metadata=metadata)

    assert transformed["x1"]["type"] == "discrete"


def test_transform_metadata_keeps_int_for_string_constant_fill():
    metadata = {"x1": {"type": "discrete"}}
    handler = _make_handler(
        params={
            "strategies": {"x1": MissingValueStrategy.CONSTANT.value},
            "fill_values": {"x1": "unknown"},
        }
    )

    transformed = handler.transform_metadata(metadata=metadata)

    assert transformed["x1"]["type"] == "discrete"


def test_transform_data_per_variable_drop_only_selected_columns():
    data = pd.DataFrame(
        {
            "x1": [1.0, None, 3.0],
            "x2": [10.0, 20.0, None],
            "x3": [5.0, 6.0, 7.0],
        }
    )
    handler = _make_handler(
        params={
            "strategies": {
                "x1": MissingValueStrategy.DROP.value,
                "x2": MissingValueStrategy.MEAN.value,
            }
        }
    )

    transformed = handler.transform_data(data=data)

    expected = pd.DataFrame(
        {
            "x1": [1.0, 3.0],
            "x2": [10.0, 10.0],
            "x3": [5.0, 7.0],
        },
        index=[0, 2],
    )
    pd.testing.assert_frame_equal(
        transformed,
        expected,
        check_dtype=False,
    )


def test_transform_data_per_variable_mixed_strategies():
    data = pd.DataFrame(
        {
            "x1": [1.0, None, 3.0],
            "x2": [10.0, 10.0, None],
            "x3": ["a", None, "b"],
            "x4": [100.0, None, 300.0],
        }
    )
    handler = _make_handler(
        params={
            "strategies": {
                "x1": MissingValueStrategy.MEAN.value,
                "x2": MissingValueStrategy.MOST_FREQUENT.value,
                "x3": MissingValueStrategy.CONSTANT.value,
            },
            "fill_values": {"x3": "unknown"},
        }
    )

    transformed = handler.transform_data(data=data)

    expected = pd.DataFrame(
        {
            "x1": [1.0, 2.0, 3.0],
            "x2": [10.0, 10.0, 10.0],
            "x3": ["a", "unknown", "b"],
            "x4": [100.0, None, 300.0],
        }
    )
    pd.testing.assert_frame_equal(
        transformed.reset_index(drop=True),
        expected,
        check_dtype=False,
    )


def test_transform_data_per_variable_raises_for_missing_column():
    data = pd.DataFrame({"x1": [1.0, None, 3.0]})
    handler = _make_handler(
        params={"strategies": {"unknown_var": MissingValueStrategy.MEAN.value}}
    )

    with pytest.raises(BadUserInput, match="were not found in the runtime data"):
        handler.transform_data(data=data)


@pytest.mark.parametrize(
    "strategy",
    [
        MissingValueStrategy.MEAN.value,
        MissingValueStrategy.MEDIAN.value,
        MissingValueStrategy.MOST_FREQUENT.value,
    ],
)
def test_transform_data_raises_insufficient_data_for_all_missing_column(strategy):
    data = pd.DataFrame({"x1": [None, None, None]})
    handler = _make_handler(params={"strategies": {"x1": strategy}})

    with pytest.raises(InsufficientDataError, match="has only missing values"):
        handler.transform_data(data=data)


def test_constant_imputation_with_omitted_fill_preserves_int32_and_discrete_metadata():
    data = pd.DataFrame({"x1": pd.Series([1, pd.NA, 3], dtype="Int32")})
    metadata = {"x1": {"type": "discrete"}}
    handler = _make_handler(
        params={"strategies": {"x1": MissingValueStrategy.CONSTANT.value}}
    )

    transformed, transformed_metadata = handler.transform_data_and_metadata(
        data=data,
        metadata=metadata,
    )

    assert transformed["x1"].dtype == pd.Int32Dtype()
    assert transformed["x1"].tolist() == [1, 0, 3]
    assert transformed_metadata["x1"]["type"] == "discrete"


def test_constant_imputation_int32_overflow_raises_bad_user_input():
    data = pd.DataFrame({"x1": pd.Series([1, pd.NA, 3], dtype="Int32")})
    handler = _make_handler(
        params={
            "strategies": {"x1": MissingValueStrategy.CONSTANT.value},
            "fill_values": {"x1": 2**31},
        }
    )

    with pytest.raises(BadUserInput, match="Could not apply missing values strategy"):
        handler.transform_data(data=data)
