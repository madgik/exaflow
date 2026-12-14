# Standard Scaler

Runtime wrapper: [feature_engineering/standard_scaler.py](../../exaflow/algorithms/exareme3/feature_engineering/standard_scaler.py).

## Overview

`standard_scaler` is a preprocessing step that creates one standardized numerical
column per source while retaining the original columns. Derived columns are
available to the downstream analysis within the same request; stored datasets
are unchanged.

## Inputs

### Parameters

Select distinct numerical sources in the step's required `variables` list.
The position of each source determines its matching output name.
Include Missing Values Handler earlier in the request and configure strategies
that drop or fill missing values in the selected sources.

| Parameter | Description | Default |
| --- | --- | --- |
| `new_column_names` | One nonblank, unique output name per source, in matching order. Names must not collide with existing variables. | Required |

Example preprocessing entries

```json
[
  {
    "name": "missing_values_handler",
    "variables": ["crp", "subjectage"],
    "parameters": {
      "strategies": {"crp": "median", "subjectage": "median"}
    }
  },
  {
    "name": "standard_scaler",
    "variables": ["crp", "subjectage"],
    "parameters": {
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

Before fitting, the runtime applies the configured minimum row count to each
worker's input. It uses the total number of rows after earlier preprocessing.
Within an eligible worker, a dataset with fewer rows can still influence the fit.
Paired summaries of source and scaled columns can reveal fitted parameters.

Infinite inputs and globally unobserved sources use `BadUserInput` (HTTP 460).
Missing values in scaled columns and nonfinite computed statistics use
`AnalysisExecutionError` (HTTP 462). Invalid internal fitted state uses the
existing system-error path.
Shared execution boundaries own error translation and aggregation cleanup.

## Outputs

| Output | Description |
| --- | --- |
| Transformed data | Original columns plus `new_column_names[i]`, derived from `variables[i]` in the same row order. |
| Transformed metadata | Original metadata plus numerical `REAL` declarations for the derived columns. |

The step has no separate analysis response. Output visibility follows the selected
downstream algorithm; no fitted model or raw transformed observations are added
to the response by this step.
