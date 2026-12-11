# Logistic Regression

Runtime wrapper: [linear_model/logistic_regression.py](../../exaflow/algorithms/exareme3/linear_model/logistic_regression.py).

The CV wrapper is colocated at `linear_model/logistic_regression_cv.py`.
Shared federated cross-validation utilities remain under `model_selection`.

## Overview

Logistic regression models a binary outcome as a function of numerical and/or
categorical covariates. The selected positive class is encoded as `1`; the other declared
level is encoded as `0`.

## Inputs

### Required inputs

| Input | Description |
|---|---|
| `y` | Binary outcome variable. Only variables declared `binary` are accepted; `nominal` and `ordinal` variables are rejected, never converted. |
| `x` | One or more numerical or categorical covariates. |

### Parameters

| Parameter | Description | Default |
|---|---|---|
| `positive_class` | One of the two declared levels of `y`, treated as the positive outcome. | Required |

## Method

The mathematical method, library API, aggregation flow, numerical decisions, reference comparisons, and limitations are documented in [Binary logistic regression](../../exaflow/algorithms/fedloom/docs/logistic_regression.md).

## Application integration

The wrapper requires `y` to be declared `binary`: `nominal` and `ordinal` outcomes are rejected, never converted. The selected `positive_class` is one of the two declared levels; it is mapped to `1` and the other level to `0`. Covariates are coded by CDE type (`binary` 0/1, `ordinal` `0..K-1` in declared level order, `nominal` one-hot), and a missing value or undeclared level in a `binary` or `ordinal` covariate raises an error. The model always includes an intercept. Required missing-value preprocessing runs before fitting.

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

## Variable types and coding

`y` must be `binary` with declared enumerations `[0, 1]`. `positive_class` is required and must be one of the integer codes declared for `y` (`0` or `1`); that code is mapped to outcome `1` and the other code to `0`. Covariates are coded as in the shared page (`binary` raw `0.0/1.0` named `var[1]`, `ordinal` `0..K-1` from `1..K` with equal spacing, `nominal` one-hot); a `binary` or `ordinal` covariate with a single observed value raises an error.
See [Data Types, Storage and Variable Coding](../data-types-and-coding.md) for the storage types and the coding rules shared by all algorithms.
