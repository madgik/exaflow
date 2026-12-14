# Simple Imputer

Runtime wrapper: [missing_values/simple_imputer.py](../../exaflow/algorithms/exareme3/missing_values/simple_imputer.py).

## Overview and inputs

`simple_imputer` creates one imputed output per selected source. Sources, rows,
and stored datasets remain unchanged. Outputs are available to subsequent
preprocessing and the downstream analysis in the same request.

| Parameter | Meaning | Default |
| --- | --- | --- |
| `source_variables` | Ordered nonempty list of distinct available sources. | Required |
| `new_column_names` | Equally many nonblank, unique, noncolliding output names, in source order. | Required |
| `strategy` | `mean`, `median`, `most_frequent`, or `constant`. | `mean` |
| `fill_values` | Per-source constant overrides; omit when unused. Explicit empty dictionaries follow the common request validator's rejection rule. | No overrides; numerical constant fills use `0`. |

```json
{
  "name": "simple_imputer",
  "parameters": {
    "source_variables": ["subjectageyears", "apoe4"],
    "new_column_names": ["age_filled", "apoe_filled"],
    "strategy": "constant",
    "fill_values": {"apoe4": "0"}
  }
}
```

## Method and categorical contract

Mean and median accept numerical sources only and fit pooled rather than
per-site statistics. Median is a refined-histogram approximation, not a promise
of equality to linear sample-median interpolation. Categorical `most_frequent`
uses approved metadata enumerations and pooled counts. It rejects unknown codes
and mismatched code types; no observed category union is performed. Ties follow
the approved metadata order, retained through the existing transport ordering.
Numerical mode is not exposed.

Constant imputation supports mixed source groups. Numerical fills default to
zero; every categorical source requires an explicit approved fill code. Codes
are interpreted according to their declared source type, not guessed from the
appearance of observations. Categorical output type and enumeration labels are
preserved. All numerical outputs are `REAL`, including integer sources whose
mean may be fractional.

See the [library method](../../exaflow/algorithms/fedloom/docs/simple_imputer.md)
for mathematics, aggregated quantities, flow, fitted state, errors and numerical
limitations.

## Application integration and outputs

Output count follows `source_variables` automatically; callers supply no count,
output type, vocabulary, recipe, or fitted-state parameter. Shared source-derived
output declarations preserve categorical metadata and declare numerical output
promotion. The same resolver and metadata checks run at validation and execution.
The wrapper restores source-list order after native categorical/numerical group
selection. Metadata reaches the step through the preprocessing base's opt-in
`metadata` argument, without changing worker orchestration.

The response belongs to the downstream analysis. This step does not expose a
model, raw rows, fitted recipe, or cross-request replay. Native transformer
fitting returns `None`; learned state stays inside the invocation.

## Existing handler, errors and privacy

The existing `missing_values_handler` remains unchanged: it can drop rows or
replace values in place using local statistics. This new step instead fits
pooled replacements and creates derived columns; it does not duplicate or
replace the local handler's semantics.

Existing row privacy checks and downstream masking remain in effect. No
per-dataset/non-missing threshold or silent participant exclusion is added.
Empty sites are supported. Globally unobserved sources fail for mean, median,
and mode; constant imputation can fill them. Fitted replacements and paired
source/output summaries are not a differential-privacy guarantee.
Imputation increases the number of non-missing values in a derived column, so
its summary can become reportable even when the original source group was
masked. Downstream masking still applies to the actual transformed values;
consumers must account for this when choosing a release policy.

Observation/strategy/fill failures use the existing `BadUserInput` path (HTTP
460). Recognized numerical fitting failures use HTTP 462. Internal vocabulary
configuration or fitted-state defects use the system-error path. Shared
boundaries own translation, peer cancellation and aggregation cleanup.
