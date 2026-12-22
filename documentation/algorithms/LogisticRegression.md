# Logistic Regression

Runtime wrapper: [linear_model/logistic_regression.py](../../exaflow/algorithms/exareme3/linear_model/logistic_regression.py).

The CV wrapper is colocated at `linear_model/logistic_regression_cv.py`.
Shared federated cross-validation utilities remain under `model_selection`.

## Overview

Logistic regression models an outcome as a function of numerical and/or
categorical covariates. Both logistic regression and cross-validation require
a binary outcome. The selected event code is modeled as `1` and the other as `0`.

## Inputs

### Required inputs

| Input | Description |
|---|---|
| `y` | One `binary` outcome variable. |
| `x` | One or more numerical or categorical covariates. |

### Parameters

| Parameter | Description | Default |
|---|---|---|
| `positive_class` | Integer `0` or `1` identifying the event in `y`. | Required |

## Method

The mathematical method, library API, aggregation flow, numerical decisions, reference comparisons, and limitations are documented in [Binary logistic regression](../../exaflow/algorithms/fedloom/docs/logistic_regression.md).

## Application integration

Requests passing nominal or ordinal outcomes directly now fail validation,
even with two levels. To preserve an existing one-vs-rest analysis, use
[Binary Column Creator](PreprocessingSteps.md#binary-column-creation) after
missing-value handling. Filter for the previous positive code. Matching rows
receive `1` and all other rows receive `0`. Use the new column as `y` and set
`positive_class` to `1`. The response field `dependent_var` then names the derived
column. Existing binary outcomes can keep either event code.

Covariates are coded by CDE type (`binary` 0/1, `ordinal` `0..K-1` in declared level order, `nominal`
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
