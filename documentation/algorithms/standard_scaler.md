# Standard Scaler

Runtime wrapper: [feature_engineering/standard_scaler.py](../../exaflow/algorithms/exareme3/feature_engineering/standard_scaler.py).

## Overview

`standard_scaler` is a preprocessing step that creates one standardized numerical
column per source while retaining the original columns. Derived columns are
available to the downstream analysis within the same request; stored datasets
are unchanged.

## Inputs

### Parameters

| Parameter | Description | Default |
| --- | --- | --- |
| `source_variables` | Nonempty ordered list of distinct numerical variables available in the current input. Integer and real sources are accepted; categorical variables are rejected. | Required |
| `new_column_names` | One nonblank, unique output name per source, in matching order. Names must not collide with existing variables. | Required |

Example preprocessing entries

```json
[
  {
    "name": "missing_values_handler",
    "parameters": {
      "strategies": {"crp": "median", "subjectage": "median"}
    }
  },
  {
    "name": "standard_scaler",
    "parameters": {
      "source_variables": ["crp", "subjectage"],
      "new_column_names": ["crp_scaled", "age_scaled"]
    }
  }
]
```

`crp_scaled` is derived from `crp`; `age_scaled` is derived from `subjectage`.
Output count is inferred from the source-list length. There is no separate count,
method selector, fitted-recipe, or cross-request replay parameter.

## Method

See the [library method](../../exaflow/algorithms/fedloom/docs/standard_scaler.md)
for the mathematical model, pooled statistics, numerical decisions, reference
comparisons, and limitations.

## Application integration

The step fits all selected sources together, appends the derived columns, and
declares their metadata for downstream use. Parameter-name membership and output
names use shared validation. The step additionally validates numerical source
metadata and distinct source selections. Fitted state is internal to execution;
it is not retained between analysis requests.

The existing worker row checks and downstream summary masking remain in effect.
The step adds no per-dataset or per-feature non-missing threshold and does not
exclude small groups from fitting. Masked groups can still influence fitted
statistics; paired source/derived summaries can reveal those statistics. This
is not a differential-privacy guarantee.

Infinite inputs and globally unobserved sources use `BadUserInput` (HTTP 460).
Nonfinite computed statistics use `AnalysisExecutionError` (HTTP 462). Invalid
internal fitted state uses the existing system-error path, not a user-input error.
Shared execution boundaries own error translation and aggregation cleanup.

## Outputs

| Output | Description |
| --- | --- |
| Transformed data | Original columns plus `new_column_names[i]`, derived from `source_variables[i]` without changing row order. |
| Transformed metadata | Original metadata plus numerical `REAL` declarations for the derived columns. |

The step has no separate analysis response. Output visibility follows the selected
downstream algorithm; no fitted model or raw transformed observations are added
to the response by this step.
