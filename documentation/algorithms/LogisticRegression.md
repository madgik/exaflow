# Logistic Regression

Runtime wrapper: [linear_model/logistic_regression.py](../../exaflow/algorithms/exareme3/linear_model/logistic_regression.py).

The CV wrapper is colocated at `linear_model/logistic_regression_cv.py`.
Shared federated cross-validation utilities remain under `model_selection`.

## Overview

Logistic regression models an outcome as a function of numerical and/or
categorical covariates. The outcome may be `binary`, `ordinal`, or `nominal`;
the selected positive class is encoded as `1` and every other declared level
is encoded as `0`.

## Inputs

### Required inputs

| Input | Description |
|---|---|
| `y` | Outcome variable. `binary`, `ordinal`, and `nominal` variables are accepted and converted to binary with `positive_class`. |
| `x` | One or more numerical or categorical covariates. |

### Parameters

| Parameter | Description | Default |
|---|---|---|
| `positive_class` | One of the declared levels of `y`, treated as the positive outcome. | Required |

## Method

The mathematical method, library API, aggregation flow, numerical decisions, reference comparisons, and limitations are documented in [Binary logistic regression](../../exaflow/algorithms/fedloom/docs/logistic_regression.md).

## Application integration

The wrapper accepts `binary`, `ordinal`, and `nominal` outcomes; the outcome
is converted to binary rather than rejected. The selected `positive_class` is
one of the declared levels of `y`; it is mapped to `1` and all other declared
levels to `0`. Levels are never inferred or collapsed. Covariates are coded by
CDE type (`binary` 0/1, `ordinal` `0..K-1` in declared level order, `nominal`
one-hot), and a missing value or undeclared level in a `binary` or `ordinal`
covariate raises an error. The model always includes an intercept. Required
missing-value preprocessing runs before fitting.

## Outputs

| Field | Description |
|---|---|
| `n_obs` | Number of observations used for fitting. |
| `coefficients` | Estimated coefficients including intercept. |
| `stderr` | Standard errors. |
| `lower_ci`, `upper_ci` | Confidence interval bounds. |
| `z_scores` | Wald z statistics. |
| `pvalues` | Two-sided coefficient p-values. |
| `df_model` | Model degrees of freedom. |
| `df_resid` | Residual degrees of freedom. |
| `r_squared_cs` | Cox-Snell pseudo R-squared. |
| `r_squared_mcf` | McFadden pseudo R-squared. |
| `ll0` | Null-model log-likelihood. |
| `ll` | Fitted-model log-likelihood. |
| `aic` | Akaike information criterion. |
| `bic` | Bayesian information criterion. |
