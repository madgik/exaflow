import pandas as pd
import pytest

from exaflow import exareme3_preprocessing_step_classes
from exaflow.algorithms.exareme3.outliers.outlier_winsorizer import OutlierWinsorizer
from exaflow.algorithms.fedloom.outliers.outlier_report import OutlierStrategy
from exaflow.algorithms.fedloom.outliers.outlier_report import OutlierTail
from exaflow.algorithms.specifications import ParameterDictValueType
from exaflow.algorithms.utils.inputdata_utils import Inputdata
from exaflow.worker import config as worker_config
from exaflow.worker.exareme3.udf import udf_service
from exaflow.worker_communication import BadUserInput
from exaflow.worker_communication import InsufficientDataError


def _make_winsorizer(params):
    return OutlierWinsorizer(params=params)


@pytest.fixture(autouse=True)
def winsorizer_minimum_row_count(monkeypatch):
    monkeypatch.setattr(worker_config.privacy, "minimum_row_count", 1)


def _validate(winsorizer):
    winsorizer.validate_params(
        inputdata=Inputdata(
            data_model="dm:0.1",
            datasets=["d1"],
            variables=["x1", "x2", "x_cat", "y1"],
        ),
        metadata={
            "x1": {"is_categorical": False, "min": -100.0, "max": 100.0},
            "x2": {"is_categorical": False},
            "x_cat": {"is_categorical": True},
            "y1": {"is_categorical": False},
        },
    )


def test_preprocessing_step_is_discovered():
    assert (
        exareme3_preprocessing_step_classes["outlier_winsorizer"] is OutlierWinsorizer
    )


def test_get_specification_has_expected_shape():
    spec = OutlierWinsorizer.get_specification()

    assert spec.name == "outlier_winsorizer"
    assert spec.enabled is True
    assert set(spec.parameters.keys()) == {"strategies", "tails", "folds"}
    assert spec.parameters["strategies"].required is True
    assert spec.parameters["strategies"].dict_values_enums.source == [
        OutlierStrategy.GAUSSIAN.value,
        OutlierStrategy.IQR.value,
        OutlierStrategy.MAD.value,
        OutlierStrategy.QUANTILE.value,
    ]
    assert spec.parameters["tails"].dict_values_enums.source == [
        OutlierTail.LEFT.value,
        OutlierTail.RIGHT.value,
        OutlierTail.BOTH.value,
    ]
    assert spec.parameters["folds"].dict_values_type == ParameterDictValueType.REAL


def test_validate_params_accepts_per_variable_configuration():
    winsorizer = _make_winsorizer(
        {
            "strategies": {"x1": "iqr", "y1": "quantile"},
            "tails": {"x1": "left", "extra": "ignored"},
            "folds": {"y1": 0.1, "extra": "ignored"},
        }
    )

    _validate(winsorizer)


@pytest.mark.parametrize(
    "params, message",
    [
        ({"strategies": {"x_cat": "iqr"}}, "can only be used for numerical"),
        (
            {"strategies": {"x1": "iqr"}, "folds": {"x1": 0}},
            "Invalid outlier fold",
        ),
        (
            {"strategies": {"x1": "quantile"}, "folds": {"x1": 0.5}},
            "Invalid outlier fold",
        ),
    ],
)
def test_validate_params_rejects_invalid_configuration(params, message):
    winsorizer = _make_winsorizer(params)

    with pytest.raises(BadUserInput, match=message):
        _validate(winsorizer)


def test_transform_variables_returns_identity():
    winsorizer = _make_winsorizer({"strategies": {"x1": "iqr"}})

    transformed_variables = winsorizer.transform_variables(
        variables=["x1", "x2", "y1"],
    )

    assert transformed_variables == ["x1", "x2", "y1"]


def test_transform_metadata_returns_copy():
    metadata = {"x1": {"is_categorical": False}}
    winsorizer = _make_winsorizer({"strategies": {"x1": "iqr"}})

    transformed = winsorizer.transform_metadata(metadata=metadata)
    transformed["x1"]["is_categorical"] = True

    assert metadata["x1"]["is_categorical"] is False


def test_transform_metadata_promotes_configured_int_variable_to_real():
    metadata = {
        "x1": {"is_categorical": False, "sql_type": "int"},
        "x2": {"is_categorical": False, "sql_type": "int"},
    }
    winsorizer = _make_winsorizer({"strategies": {"x1": "iqr"}})

    transformed = winsorizer.transform_metadata(metadata=metadata)

    assert transformed["x1"]["sql_type"] == "real"
    assert transformed["x2"]["sql_type"] == "int"
    assert metadata["x1"]["sql_type"] == "int"


def test_transform_data_returns_same_dataframe_when_no_rules():
    data = pd.DataFrame({"v": [1.0, 2.0], "passthrough": ["a", "b"]})

    transformed = _make_winsorizer({}).transform_data(data=data)

    assert transformed is data


def test_transform_data_clips_in_place_and_preserves_unconfigured_columns():
    data = pd.DataFrame(
        {
            "v": [-100.0, 10.0, 11.0, 12.0, 13.0, 14.0, 100.0],
            "passthrough": ["a", "b", "c", "d", "e", "f", "g"],
        }
    )

    transformed = _make_winsorizer({"strategies": {"v": "iqr"}}).transform_data(
        data=data
    )

    assert transformed is data
    assert data["v"].tolist() == [6.0, 10.0, 11.0, 12.0, 13.0, 14.0, 18.0]
    assert data["passthrough"].tolist() == ["a", "b", "c", "d", "e", "f", "g"]


@pytest.mark.parametrize(
    "tail, expected_min, expected_max",
    [
        ("left", 6.0, 100.0),
        ("right", -100.0, 18.0),
        ("both", 6.0, 18.0),
    ],
)
def test_transform_data_respects_tail_selection(tail, expected_min, expected_max):
    data = pd.DataFrame(
        {
            "v": [-100.0, 10.0, 11.0, 12.0, 13.0, 14.0, 100.0],
        }
    )

    transformed = _make_winsorizer(
        {"strategies": {"v": "iqr"}, "tails": {"v": tail}}
    ).transform_data(data=data)

    assert transformed["v"].min() == expected_min
    assert transformed["v"].max() == expected_max


def _apply_winsorizer(data, *, handler_strategies, strategies=None):
    transformed, _ = udf_service._apply_preprocessing_steps_to_data_and_metadata(
        data=data,
        metadata={column: {"sql_type": "real"} for column in data.columns},
        preprocessing=[
            {
                "name": "missing_values_handler",
                "parameters": {"strategies": handler_strategies},
            },
            {
                "name": "outlier_winsorizer",
                "parameters": {"strategies": strategies or {"v": "iqr"}},
            },
        ],
        check_min_rows=False,
        agg_client=None,
    )
    return transformed


@pytest.mark.parametrize(
    "strategy, index, cap",
    [("median", [10, 20, 30, 40, 50, 60], 6.0), ("drop", [20, 30, 40, 50, 60], 7.0)],
)
def test_worker_winsorizes_after_missing_values_handler(strategy, index, cap):
    data = pd.DataFrame(
        {
            "v": [None, 1, 2, 3, 4, 100],
            "other": [None, "a", None, "c", "d", "e"],
        },
        index=[10, 20, 30, 40, 50, 60],
    )

    result = _apply_winsorizer(data, handler_strategies={"v": strategy})

    assert result.index.tolist() == index
    assert result.loc[60, "v"] == cap
    assert result["v"].notna().all()
    assert pd.isna(result.loc[30, "other"])


@pytest.mark.parametrize("invalid", [None, "not a number"])
def test_winsorizer_rejects_residual_invalid_values_before_clipping(invalid):
    data = pd.DataFrame(
        {"v": [-100.0, 1.0, 2.0, 3.0, 4.0], "other": [invalid, 1, 2, 3, 4]}
    )
    original = data.copy()
    winsorizer = _make_winsorizer({"strategies": {"v": "iqr", "other": "iqr"}})

    with pytest.raises(BadUserInput, match="complete numerical values.*other"):
        winsorizer.transform_data(data=data)

    pd.testing.assert_frame_equal(data, original)


def test_worker_winsorizer_rejects_missing_configured_column():
    data = pd.DataFrame({"v": [1, 2, 3]})

    with pytest.raises(BadUserInput, match="requires input columns.*missing"):
        _apply_winsorizer(
            data, handler_strategies={"v": "drop"}, strategies={"missing": "iqr"}
        )


def test_worker_winsorizer_checks_privacy_floor_even_when_udf_opts_out(monkeypatch):
    monkeypatch.setattr(worker_config.privacy, "minimum_row_count", 3)
    data = pd.DataFrame({"v": [None, 1.0, 2.0], "other": [1, None, 2]})

    with pytest.raises(InsufficientDataError, match="2 rows; minimum required is 3"):
        _apply_winsorizer(
            data,
            handler_strategies={"v": "drop"},
            strategies={"v": "iqr", "other": "iqr"},
        )


def test_transform_data_and_metadata_updates_metadata_from_bounds():
    data = pd.DataFrame(
        {
            "x1": [10.0, 11.0, 12.0, 13.0, 14.0, 100.0],
        }
    )
    metadata = {
        "x1": {
            "is_categorical": False,
            "sql_type": "int",
            "min": -100.0,
            "max": 100.0,
        }
    }
    winsorizer = _make_winsorizer({"strategies": {"x1": "iqr"}})

    transformed, transformed_metadata = winsorizer.transform_data_and_metadata(
        data=data,
        metadata=metadata,
    )

    assert transformed["x1"].min() == 10.0
    assert transformed["x1"].max() == 17.5
    assert transformed_metadata["x1"]["min"] == 7.5
    assert transformed_metadata["x1"]["max"] == 17.5
    assert transformed_metadata["x1"]["sql_type"] == "real"
    assert metadata["x1"]["min"] == -100.0
