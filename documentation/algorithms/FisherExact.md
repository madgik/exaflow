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

Both parameters are required. Select an integer code from each variable's own
enumeration. Each variable must have both levels present across the analysis
after missing-value handling.

| Parameter | Meaning |
|---|---|
| `positive_class_x` | Factor code (`0` or `1`) defining the group of interest. |
| `positive_class_y` | Outcome code (`0` or `1`) defining the event. |

The factor groups form the rows and the outcomes form the columns. Each
selected code comes second. The odds ratio compares the odds of the selected
event in the selected factor group with its odds in the other group. A value
above one means higher odds in the selected group. Switching either choice
alone inverts the odds ratio. Switching both preserves it. The test is
two-sided, so these changes leave the p-value unchanged.

For example, the following algorithm block compares the odds of `gender = 1`
in the `alzheimerstatus = 0` group with those in the `alzheimerstatus = 1` group.

```json
{
  "name": "fisher_exact",
  "x": ["alzheimerstatus"],
  "y": ["gender"],
  "parameters": {"positive_class_x": 0, "positive_class_y": 1}
}
```

This returns `x_labels = [1, 0]` and `y_labels = [0, 1]`. To reproduce the
previous table order and results, set both parameters to `1`. Requests
omitting either parameter now fail validation.

## Method

The mathematical method, library API, aggregation flow, numerical decisions, reference comparisons, and limitations are documented in [Fisher's exact test](../../exaflow/algorithms/fedloom/docs/fisher_exact.md).

## Outputs

| Field | Description |
|---|---|
| `odds_ratio` | Estimated odds ratio. |
| `p_value` | Two-sided exact p-value. |
| `x_labels` | Factor codes in row order, selected code last. |
| `y_labels` | Outcome codes in column order, selected code last. |
