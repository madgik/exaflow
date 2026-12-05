# Robust Scaler

Runtime wrapper: [feature_engineering/robust_scaler.py](../../exaflow/algorithms/exareme3/feature_engineering/robust_scaler.py).

## Overview

`robust_scaler` creates median/IQR-scaled numerical columns while retaining their
sources. Derived columns are available to downstream analysis in the same
request; stored datasets remain unchanged.

## Inputs

| Parameter | Description | Default |
| --- | --- | --- |
| `source_variables` | Nonempty ordered list of distinct numerical variables available in the current input. Integer and real sources are accepted; categorical sources are rejected. | Required |
| `new_column_names` | One nonblank unique new name per source in matching order, without collisions with existing variables. | Required |

```json
{
  "name": "robust_scaler",
  "parameters": {
    "source_variables": ["crp", "subjectage"],
    "new_column_names": ["crp_robust", "age_robust"]
  }
}
```

Output count follows the source-list length automatically. There is no
`n_variables`, method selector, configurable quantile range, fitted-recipe, or
cross-request replay parameter.

## Method

Each source is centered by its estimated pooled median and divided by its
estimated pooled IQR (75th minus 25th percentile); exactly zero IQR uses one.
Missing values remain missing. Histograms are refined using the existing
percentile machinery, not a single coarse histogram. Quartiles are approximate
and need not equal linearly interpolated sample quantiles.
For numerical stability, histograms use a shared translation; fitted centers
and quartiles retain the original units.

The [canonical library method](../../exaflow/algorithms/fedloom/docs/robust_scaler.md)
documents the mathematical model, aggregated quantities, flow, numerical
decisions, reference comparisons, and limitations.

## Application integration

The step fits all selected sources in common order, appends the derived columns,
and declares numerical `REAL` metadata. Shared parameter/output validation checks
membership, counts, and names. The step checks distinct selections and numerical
source metadata; a column-name reference alone does not constrain its type.
Fitted state stays internal to execution.

Empty sites participate when permitted by the existing execution path. The step
adds no per-dataset or per-feature privacy floor or silent group exclusion.
Common worker row checks and downstream masking remain unchanged. Paired source
and derived summaries may reveal fitted statistics; this is not a differential
privacy guarantee.

Infinite data and globally unobserved sources use `BadUserInput` (HTTP 460).
Recognized numerical fitting failures use `AnalysisExecutionError` (HTTP 462).
Invalid internal fitted state uses the existing system-error path. Shared
execution boundaries own translation, distributed cancellation, and cleanup.

## Outputs

| Output | Description |
| --- | --- |
| Data | Original columns plus `new_column_names[i]` derived from `source_variables[i]`, preserving row order. |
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
