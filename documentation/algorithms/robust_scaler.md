# Robust Scaler

Runtime wrapper: [feature_engineering/robust_scaler.py](../../exaflow/algorithms/exareme3/feature_engineering/robust_scaler.py).

## Overview

`robust_scaler` creates median/IQR-scaled numerical columns while retaining their
sources. Derived columns are available to downstream analysis in the same
request; stored datasets remain unchanged.

## Inputs

Select distinct numerical sources in the step's required `variables` list.
Run Missing Values Handler first and configure it to drop or fill missing
values in the selected sources.

| Parameter | Description | Default |
| --- | --- | --- |
| `new_column_names` | One nonblank unique new name per source in matching order, without collisions with existing variables. | Required |

```json
[
  {
    "name": "missing_values_handler",
    "variables": ["crp", "subjectage"],
    "parameters": {"strategies": {"crp": "median", "subjectage": "median"}}
  },
  {
    "name": "robust_scaler",
    "variables": ["crp", "subjectage"],
    "parameters": {"new_column_names": ["crp_robust", "age_robust"]}
  }
]
```

Output count follows the source-list length automatically. There is no
`n_variables`, method selector, configurable quantile range, fitted-recipe, or
cross-request replay parameter.

## Method

Each source is centered by its estimated pooled median and divided by its
estimated pooled IQR (75th minus 25th percentile). Exactly zero IQR uses one.
The method refines histograms iteratively to estimate quartiles. These estimates
can differ from linearly interpolated sample quantiles.
For numerical stability, histograms use a shared translation; fitted centers
and quartiles retain the original units.

The [canonical library method](../../exaflow/algorithms/fedloom/docs/robust_scaler.md)
documents the mathematical model, aggregated quantities, flow, numerical
decisions, reference comparisons, and limitations.

## Application integration

The step fits all selected sources in common order, appends the derived columns,
and declares numerical `REAL` metadata. Shared validation checks the source
selections and output names. Fitted state stays internal to execution.

Before fitting, each worker must meet the configured minimum row count after
earlier preprocessing. The check counts that worker's full input, so individual
datasets on an eligible worker can contribute even when they have fewer rows.
Paired source and derived summaries can reveal fitted parameters.

Infinite data and globally unobserved sources use `BadUserInput` (HTTP 460).
Incomplete scaled outputs and recognized numerical fitting failures use
`AnalysisExecutionError` (HTTP 462).
Invalid internal fitted state uses the existing system-error path. Shared
execution boundaries own translation, distributed cancellation, and cleanup.

## Outputs

| Output | Description |
| --- | --- |
| Data | Original columns plus `new_column_names[i]` derived from `variables[i]`, preserving row order. |
| Metadata | Original metadata plus numerical `REAL` declarations for generated columns. |

This preprocessing step has no separate analysis response and releases no fitted
model or raw transformed observations. The selected downstream analysis controls
the response. Further preprocessing can select the generated columns.

## Validation and limitations

Standalone tests cover reference accuracy, empty/uneven partitions, missing and
constant features, ties, extreme outliers, fitted-state validation, transport,
and worker cleanup. HTTP tests compare source and generated summaries with
independent NumPy empirical-CDF references on the fixtures, and with
scikit-learn's linear-interpolated reference separately on the larger pooled
fixture at explicit approximation tolerances. The 15-row fixture can have
appreciable interpolation differences; it is not subject to an arbitrary shared
percentage tolerance.
The fixed refinement budget does not guarantee exact quantiles for arbitrary
distributions. See the library method for the supported accuracy contract.
