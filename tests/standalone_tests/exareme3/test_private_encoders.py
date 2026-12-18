"""The one-hot and ordinal encoders are public fedloom building blocks, not Exareme3 steps."""

import importlib

import pytest

import exaflow.algorithms.fedloom as fedloom
import exaflow.algorithms.fedloom.feature_engineering as feature_engineering
from exaflow import exareme3_algorithm_classes
from exaflow import exareme3_preprocessing_step_classes


@pytest.mark.parametrize(
    "module",
    [
        "exaflow.algorithms.fedloom.feature_engineering.one_hot_encoder",
        "exaflow.algorithms.fedloom.feature_engineering.ordinal_encoder",
    ],
)
def test_encoder_modules_exist(module):
    assert importlib.import_module(module) is not None


def test_encoders_are_exported_by_fedloom():
    assert set(feature_engineering.__all__) == {
        "AsinhTransformer",
        "Log1pTransformer",
        "MinMaxScaler",
        "MaxAbsScaler",
        "OneHotEncoder",
        "OrdinalEncoder",
        "RobustScaler",
        "SqrtTransformer",
        "StandardScaler",
    }
    for name in ("OneHotEncoder", "OrdinalEncoder"):
        assert hasattr(fedloom, name)
        assert name in fedloom.__all__
        assert hasattr(feature_engineering, name)


def test_encoders_are_not_algorithms_or_preprocessing_steps():
    published = {
        *exareme3_algorithm_classes,
        *exareme3_preprocessing_step_classes,
    }
    assert not {name for name in published if "encoder" in name or "one_hot" in name}
