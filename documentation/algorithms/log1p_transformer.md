# Log1p transformation

Runtime wrapper: [feature_engineering/log1p_transformer.py](../../exaflow/algorithms/exareme3/feature_engineering/log1p_transformer.py).

## Overview

`log1p_transformer` appends one numerical output per selected source while
retaining the original columns. Derived columns are available to downstream
analysis within the same request; stored datasets are unchanged.

## Inputs

Select distinct numerical sources in the step’s `variables` list. Run Missing
Values Handler first to drop or fill missing source values.

| Parameter | Description | Default |
| --- | --- | --- |
| `new_column_names` | One unique, nonblank, noncolliding name per source in matching order. | Required |

```json
[
  {
    "name": "missing_values_handler",
    "variables": ["crp", "subjectage"],
    "parameters": {"strategies": {"crp": "median", "subjectage": "median"}}
  },
  {
    "name": "log1p_transformer",
    "variables": ["crp", "subjectage"],
    "parameters": {"new_column_names": ["crp_prepared", "age_prepared"]}
  }
]
```

Output count is inferred from the source-list length. Integer and real numerical
sources are accepted; categorical sources are rejected. There are no method,
count, recipe, or cross-request replay parameters.

## Method and integration

See the [library method](../../exaflow/algorithms/fedloom/docs/log1p_transformer.md)
for the function, numerical decisions, domain, and reference comparisons.

Non-missing observations must be nonnegative. Although the mathematical function also admits -1 < x < 0, this step retains its nonnegative source contract.
Infinite observations are rejected. The worker checks that each generated
column is complete before passing it to later steps.

The step declares no aggregation-server component. Fitting records source
schema locally and performs no collective operation. An aggregation client
needed by the downstream analysis does not make the transformation aggregate.

## Outputs and limitations

Outputs have real numerical metadata declared through the common outputs
contract. Source values and metadata are retained. Ordered preprocessing steps
can consume an earlier derived column using the existing request-list execution;
no nested pipeline contract or shared pipeline implementation is added.

Existing worker row checks, downstream suppression, cancellation, and cleanup
remain unchanged. No per-dataset or per-feature privacy floor is added.
Negative observations cause a request error, not silent row or participant removal.

There is no new mathematical fit state to return to the client. A pointwise
transformation is not differential privacy and does not guarantee normality.

## Validation and rollback

Standalone tests cover mathematical values, nullable data, empty partitions,
zero collectives, specifications/DTOs, ordered outputs, metadata, transport,
and the actual worker execution path. Production tests compare downstream
summaries with independently prepared fixture references, including sequential
requests after errors. No longitudinal cases are added.

Rollback removes this step and its exports; no data migration is required.
