from unittest.mock import Mock

import numpy as np
import pytest

from exaflow.algorithms.fedloom.cluster.kmeans import KMeans
from exaflow.algorithms.fedloom.decomposition.pca import PCA
from exaflow.algorithms.fedloom.exceptions import FedError
from exaflow.algorithms.fedloom.linear_model.cox_regression_classical import (
    ClassicalCoxRegression,
)
from exaflow.algorithms.fedloom.linear_model.cox_regression_classical import (
    ClassicalCoxRegressionResults,
)
from exaflow.algorithms.fedloom.linear_model.cox_regression_stacked import (
    StackedCoxRegression,
)
from exaflow.algorithms.fedloom.linear_model.cox_regression_stacked import (
    StackedCoxRegressionResults,
)
from exaflow.algorithms.fedloom.linear_model.ols import OLS
from exaflow.algorithms.fedloom.linear_model.ols import OLSResults
from exaflow.algorithms.fedloom.mixed_effects.glmm_binary import GLMMBinary
from exaflow.algorithms.fedloom.mixed_effects.glmm_binary import GLMMBinaryResults
from exaflow.algorithms.fedloom.mixed_effects.glmm_ordinal import GLMMOrdinal
from exaflow.algorithms.fedloom.mixed_effects.glmm_ordinal import GLMMOrdinalResults
from exaflow.algorithms.fedloom.mixed_effects.lmm import LMM
from exaflow.algorithms.fedloom.mixed_effects.lmm import LMMResults
from exaflow.algorithms.fedloom.naive_bayes.naive_bayes_categorical import CategoricalNB
from exaflow.algorithms.fedloom.naive_bayes.naive_bayes_gaussian import GaussianNB


@pytest.mark.parametrize(
    "factory",
    [
        OLS,
        ClassicalCoxRegression,
        StackedCoxRegression,
        GLMMBinary,
        LMM,
        lambda: GLMMOrdinal(K=2),
        lambda: GaussianNB(x_vars=["x"], labels=[0, 1]),
        lambda: CategoricalNB(y_var="y", x_vars=["x"], categories={"x": ["a", "b"]}),
    ],
)
def test_model_row_mismatch_fails_without_aggregation(factory):
    model = factory()
    client = Mock()
    y = (
        np.array([[1, 0], [2, 1]])
        if isinstance(model, (ClassicalCoxRegression, StackedCoxRegression))
        else np.array([0, 1])
    )
    kwargs = (
        {"center_ids": np.array([0])}
        if isinstance(model, (LMM, GLMMBinary, GLMMOrdinal))
        else {}
    )
    with pytest.raises(FedError):
        model.fit(np.ones((1, 1)), y, agg_client=client, **kwargs)
    assert client.mock_calls == []


@pytest.mark.parametrize(
    "factory, parameter, value",
    [
        (OLS, "fit_intercept", "false"),
        (ClassicalCoxRegression, "tol", np.nan),
        (ClassicalCoxRegression, "max_iter", 2.5),
        (StackedCoxRegression, "time_grid_strategy", "private-value"),
        (LMM, "min_iter", 1000),
        (LMM, "upper_bound", np.nan),
        (GLMMBinary, "mode_tol", 0),
        (GLMMBinary, "clip_log_sigma_bounds", (1, 0)),
        (lambda: GLMMOrdinal(K=2), "K", 2.5),
        (lambda: GLMMOrdinal(K=2), "max_step_norm", np.inf),
        (lambda: KMeans(n_clusters=2), "n_init", 1.5),
        (lambda: KMeans(n_clusters=2), "tol", np.nan),
        (lambda: GaussianNB(x_vars=["x"], labels=[0, 1]), "var_smoothing", -1),
    ],
)
def test_mutated_parameters_are_checked_before_aggregation(factory, parameter, value):
    model = factory()
    setattr(model, parameter, value)
    client = Mock()
    kwargs = (
        {"center_ids": np.array([0, 0])}
        if isinstance(model, (LMM, GLMMBinary, GLMMOrdinal))
        else {}
    )
    y = (
        np.array([[1, 0], [2, 1]])
        if isinstance(model, (ClassicalCoxRegression, StackedCoxRegression))
        else np.array([0, 1])
    )
    with pytest.raises(FedError) as error:
        model.fit(np.ones((2, 1)), y, agg_client=client, **kwargs)
    assert "private-value" not in str(error.value)
    assert client.mock_calls == []


@pytest.mark.parametrize("factory", [LMM, GLMMBinary, lambda: GLMMOrdinal(K=2)])
def test_mixed_effects_scalar_features_fail_as_input_errors(factory):
    client = Mock()
    with pytest.raises(FedError):
        factory().fit(2, [0], center_ids=np.array([0]), agg_client=client)
    assert client.mock_calls == []


@pytest.mark.parametrize("factory", [ClassicalCoxRegression, StackedCoxRegression])
def test_survival_feature_names_are_checked_before_aggregation(factory):
    client = Mock()
    with pytest.raises(FedError, match="feature name"):
        factory().fit(
            [[1], [2]], [[1, 0], [2, 1]], feature_names=["a", "b"], agg_client=client
        )
    assert client.mock_calls == []


@pytest.mark.parametrize(
    "result_type",
    [
        OLSResults,
        ClassicalCoxRegressionResults,
        StackedCoxRegressionResults,
        LMMResults,
        GLMMBinaryResults,
        GLMMOrdinalResults,
    ],
)
def test_prediction_checks_effective_feature_count(result_type):
    result = object.__new__(result_type)
    object.__setattr__(result, "params", np.ones(2))
    object.__setattr__(result, "fit_intercept", False)
    with pytest.raises(FedError, match="Prediction features must match"):
        result.predict(np.ones((3, 3)))


@pytest.mark.parametrize(
    "features", [1, np.ones((2, 2, 2)), [[np.nan]], [["private-value"]]]
)
def test_pca_validates_before_aggregation(features):
    client = Mock()
    with pytest.raises(FedError):
        PCA(client).fit(features)
    assert client.mock_calls == []


def test_pca_checks_fitted_state_before_transformation():
    with pytest.raises(FedError, match="not fitted"):
        PCA(Mock()).transform([[1]])


def test_pca_checks_existing_global_count_before_dividing():
    client = Mock()
    client.sum.side_effect = [np.array([1.0]), np.array([1.0]), np.array([1.0])]
    with pytest.raises(FedError, match="at least 2"):
        PCA(client).fit([[1.0]])
    assert client.sum.call_count == 3


@pytest.mark.parametrize(
    "factory, kwargs, attribute, expected",
    [
        (KMeans, {"n_clusters": "2"}, "n_clusters", 2),
        (ClassicalCoxRegression, {"max_iter": 3.9}, "max_iter", 3),
        (GLMMBinary, {"fit_intercept": 1}, "fit_intercept", True),
        (GLMMOrdinal, {"K": 2.9}, "K", 2),
    ],
)
def test_constructor_conversions_remain_algorithm_specific(
    factory, kwargs, attribute, expected
):
    assert getattr(factory(**kwargs), attribute) == expected


@pytest.mark.parametrize(
    "factory, parameter",
    [
        (LMM, "fit_intercept"),
        (GLMMBinary, "return_history"),
        (lambda: GLMMOrdinal(K=2), "fit_intercept"),
    ],
)
def test_mutated_boolean_parameters_are_rejected_locally(factory, parameter):
    client = Mock()
    model = factory()
    setattr(model, parameter, "false")
    with pytest.raises(FedError, match="boolean"):
        model.fit([[1]], [0], center_ids=np.array([0]), agg_client=client)
    assert client.mock_calls == []


@pytest.mark.parametrize(
    "factory, settings",
    [
        (GLMMBinary, {"clip_log_sigma_bounds": None}),
        (GLMMBinary, {"clip_log_sigma_bounds": (-np.inf, np.inf)}),
        (GLMMBinary, {"clip_log_sigma_bounds": (0, 0)}),
        (
            lambda **kwargs: GLMMOrdinal(K=2, **kwargs),
            {"clip_log_sigma_bounds": (-np.inf, np.inf)},
        ),
        (LMM, {"upper_bound": np.inf}),
    ],
)
def test_existing_unbounded_and_fixed_variance_settings_pass_validation(
    factory, settings
):
    client = Mock()
    client.sum.side_effect = RuntimeError("Validation passed")
    with pytest.raises(RuntimeError, match="Validation passed"):
        factory(**settings).fit(
            [[1], [2]], [0, 1], center_ids=np.array([0, 0]), agg_client=client
        )


@pytest.mark.parametrize(
    "factory",
    [
        lambda: GaussianNB(x_vars=["x"], labels=["a", "b"]),
        lambda: CategoricalNB(y_var="y", x_vars=["x"], categories={"x": ["a", "b"]}),
    ],
)
def test_ragged_class_labels_are_safe_local_input_errors(factory):
    client = Mock()
    with pytest.raises(FedError, match="class labels") as error:
        factory().fit([[0], [1]], [["private-value"], ["a", "b"]], agg_client=client)
    assert "private-value" not in str(error.value)
    assert client.mock_calls == []


def test_ragged_encoded_features_are_safe_local_input_errors():
    client = Mock()
    model = CategoricalNB(y_var="y", x_vars=["x"], categories={"x": ["a", "b"]})
    with pytest.raises(FedError, match="rectangular"):
        model.fit([[0], [0, 1]], [0, 1], agg_client=client)
    assert client.mock_calls == []
