# Fisher's Exact Test

## Overview

Fisher's exact test evaluates association between two binary categorical
variables using the exact probability of observing a 2 by 2 contingency table
under fixed margins.

## Inputs

### Required inputs

| Input | Description |
|---|---|
| `y` | Binary outcome variable. Only variables declared `binary` are accepted; a two-level `nominal` variable is rejected. |
| `x` | Binary factor variable. Only variables declared `binary` are accepted; a two-level `nominal` variable is rejected. |

### Parameters

No user parameters are exposed for this algorithm.

## Method

The mathematical method, library API, aggregation flow, numerical decisions, reference comparisons, and limitations are documented in [Fisher's exact test](../../exaflow/algorithms/fedloom/docs/fisher_exact.md).

## Outputs

| Field | Description |
|---|---|
| `odds_ratio` | Estimated odds ratio. |
| `p_value` | Exact p-value. |
| `x_labels` | Factor-level row labels. |
| `y_labels` | Outcome-level column labels. |

## Variable types and coding

`x` and `y` must both be `binary` (codes `0` and `1`); a `nominal` variable with two levels is rejected. The 2x2 table is built from the 0/1 codes.
See [Data Types, Storage and Variable Coding](../data-types-and-coding.md) for the storage types and the coding rules shared by all algorithms.
