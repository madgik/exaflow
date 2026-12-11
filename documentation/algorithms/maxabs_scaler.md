# Max-Abs Scaler

Runtime wrapper: [feature_engineering/maxabs_scaler.py](../../exaflow/algorithms/exareme3/feature_engineering/maxabs_scaler.py).

## Overview and inputs

`maxabs_scaler` creates one numerical column per source using pooled maximum
absolute observations. Sources and stored datasets are unchanged. Derived
columns are available to downstream analysis within the same request.

Run Missing Values Handler before this step.

| Parameter | Description | Default |
| --- | --- | --- |
| `source_variables` | Ordered, distinct numerical variables available in the request. | Required |
| `new_column_names` | One unique, nonblank, noncolliding name per source in matching order. | Required |

```json
{
  "name": "maxabs_scaler",
  "parameters": {
    "source_variables": ["crp", "subjectage"],
    "new_column_names": ["crp_maxabs", "age_maxabs"]
  }
}
```

Output count comes from the source-list length. Integer and real numerical
sources are accepted; categorical sources are rejected. There are no method,
count, recipe, or cross-request replay parameters.

## Method and integration

See the [library method](../../exaflow/algorithms/fedloom/docs/maxabs_scaler.md)
for mathematics, aggregation flow, numerical decisions, and reference comparisons.

The wrapper fits all selected sources independently, appends the derived values,
and declares real numerical metadata through the common outputs framework.

Before fitting, the runtime applies the configured minimum row count to each
worker's input after earlier preprocessing. The check counts all rows on that
worker, so datasets with fewer rows can still contribute on an eligible worker.

## Outputs and limitations

Sources retain their values and metadata. Missing values remain missing, and
empty participants are neutral where the execution path permits them. Globally
unobserved sources and infinite observations fail. Unrepresentable computations
follow the existing numerical-failure response path. Fitted state is internal.

Zero observations stay zero; nonzero constant sources map to their sign.
New values are not clipped to `[-1, 1]`, and nonzero near-zero scales are retained.
Paired source/derived summaries can reveal fitted parameters; this is not a
differential-privacy guarantee.

## Validation and rollback

Standalone tests cover reference comparisons, lifecycle, nullable inputs,
numerical limits, specifications, metadata, transport, and worker execution.
Production tests exercise the public specification and downstream Describe with
one or multiple sources and datasets, plus invalid and subsequent valid requests.
Rollback removes the new step and exports; no data migration is required.
