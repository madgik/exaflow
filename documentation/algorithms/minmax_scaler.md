# Min-Max Scaler

Runtime wrapper: [feature_engineering/minmax_scaler.py](../../exaflow/algorithms/exareme3/feature_engineering/minmax_scaler.py).

## Overview

`minmax_scaler` creates one min-max scaled numerical column per source while
retaining the original columns. Derived columns are visible to downstream
analysis in the same request; stored datasets are unchanged.

## Inputs

Run Missing Values Handler before this step.

| Parameter | Description | Default |
| --- | --- | --- |
| `source_variables` | Ordered, distinct numerical variables available in the request. | Required |
| `new_column_names` | One unique, nonblank, noncolliding name per source in matching order. | Required |
| `feature_range` | Two finite increasing bounds for the fitted output range. | `[0, 1]` |

```json
{
  "name": "minmax_scaler",
  "parameters": {
    "source_variables": ["crp", "subjectage"],
    "new_column_names": ["crp_minmax", "age_minmax"],
    "feature_range": [0, 1]
  }
}
```

Output count is inferred from `source_variables`; no count parameter is needed.
Each source is fitted independently. Numerical integer and real sources are
accepted; categorical sources are rejected.

## Method and integration

See the [library method](../../exaflow/algorithms/fedloom/docs/minmax_scaler.md)
for mathematics, aggregation flow, numerical decisions, and reference comparisons.

The wrapper fits from pooled extrema, appends the derived columns, and declares
real numerical metadata through the common outputs contract.

Before fitting, the runtime applies the configured minimum row count to each
worker's input after earlier preprocessing. The check counts all rows on that
worker, so datasets with fewer rows can still contribute on an eligible worker.

## Outputs and limitations

Each output is a real numerical column; source values and metadata are retained.
Missing values remain missing. Empty participants are neutral where the execution
path permits them. Globally unobserved sources and infinite observations fail.
Unrepresentable computations use the existing numerical-failure response path.
Fitted state is internal: there are no recipe parameters or cross-request replay.

Constant observations map to the lower bound. New values outside fitted extrema
are not clipped, and nonzero near-constant ranges are not silently treated as
constant. Paired source/derived summaries can reveal fitted parameters; this is
not a differential-privacy guarantee.

## Validation and rollback

Standalone tests cover pooled reference comparisons, lifecycle, nullable inputs,
numerical limits, specifications, metadata, transport, and worker execution.
Production tests exercise the public specification and downstream Describe with
one or multiple sources and datasets, custom bounds, and rejected requests.
Rollback removes the new step and its exports; no data migration is required.
