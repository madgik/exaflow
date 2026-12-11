# Stacked Cox Regression

## Overview

Stacked Cox regression approximates time-to-event modeling by expanding survival
data into risk-set rows and fitting a logistic regression model with time-bin
indicators. It reports covariate coefficients, approximate hazard ratios, and
classification-style model summaries from the stacked fit.

## Inputs

### Required inputs

| Input | Description |
|---|---|
| `y` | Positive numerical follow-up time. |
| `x` | Event variable plus one or more covariates. |

### Parameters

| Parameter | Description | Default |
|---|---|---|
| `event_var` | Variable from `x` used to build the binary event vector. | Required |
| `positive_class` | Level code of the binary event variable mapped to `1`; the other level maps to `0`. Must be one of the levels declared for `event_var`; nothing is inferred from the stored values. | Required |
| `time_grid_strategy` | Time discretization strategy for survival stacking. | `distinct_event_times` |
| `n_time_bins` | Bin count used only with the `uniform` time grid strategy. | `10` |

## Method

The mathematical method, library API, aggregation flow, numerical decisions, reference comparisons, and limitations are documented in [Stacked survival regression](../../exaflow/algorithms/fedloom/docs/cox_regression_stacked.md).

## Application integration

The wrapper requires `event_var` to be declared `binary` and `positive_class` to be one of its declared level codes; the selected level is mapped to `1` and the other level to `0`, and nothing is inferred from the stored values. Covariates are coded by CDE type (`binary` 0/1, `ordinal` `0..K-1` in declared level order, `nominal` one-hot), and a missing value or undeclared level in a `binary` or `ordinal` covariate raises an error. The library target is constructed as `[time, event]`. Missing-value preprocessing precedes fitting.

## Outputs

| Field | Description |
|---|---|
| `dependent_var` | Follow-up time variable. |
| `event_var` | Event variable used for event coding. |
| `indep_vars` | Covariate names after encoding. |
| `summary.n_obs` | Number of original observations. |
| `summary.n_events` | Number of observed events. |
| `summary.n_stacked_rows` | Number of expanded risk-set rows. |
| `summary.coefficients` | Covariate coefficients from the stacked model. |
| `summary.hazard_ratios` | Exponentiated covariate coefficients. |
| `summary.std_err` | Standard errors. |
| `summary.z_scores`, `summary.pvalues` | Wald test statistics and p-values. |
| `summary.r_squared_cs`, `summary.r_squared_mcf` | Pseudo R-squared values. |
| `summary.ll0`, `summary.ll` | Null and fitted log-likelihoods. |
| `summary.aic`, `summary.bic` | Information criteria. |
| `summary.time_grid_strategy` | Time-grid strategy used. |
| `summary.n_time_bins_used` | Number of time bins in the stacked design. |

## Variable types and coding

`y` is the positive numerical follow-up time. `event_var` must be `binary`; `positive_class` is required, must be one of its declared codes, and is coded `1` (the other code is `0`). The event variable is never one-hot encoded. Other covariates are coded as in the shared page (`binary` 0/1, `ordinal` `0..K-1` with equal spacing, `nominal` one-hot); a `binary` or `ordinal` covariate with a single observed value raises an error.
See [Data Types, Storage and Variable Coding](../data-types-and-coding.md) for the storage types and the coding rules shared by all algorithms.
