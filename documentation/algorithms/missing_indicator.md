# Missing Indicator

Runtime wrapper: [missing_values/missing_indicator.py](../../exaflow/algorithms/exareme3/missing_values/missing_indicator.py).

## Overview and inputs

`missing_indicator` creates one numerical integer output per source: `1` for
missing and `0` for observed. It retains all rows and source columns without
changing stored datasets.

| Parameter | Meaning |
| --- | --- |
| `source_variables` | Ordered nonempty list of distinct available numerical or categorical sources. |
| `new_column_names` | Equally many nonblank unique, noncolliding names in matching source order. |

```json
{
  "name": "missing_indicator",
  "parameters": {
    "source_variables": ["subjectageyears", "apoe4"],
    "new_column_names": ["age_was_missing", "apoe_was_missing"]
  }
}
```

## Method and outputs

Every selected source always produces an output, including complete or entirely
missing sources. Output count never depends on which site or fit observed
missing values. Integer `0/1` outputs are numerical, not categorical and not
probability estimates. Empty local inputs are supported. Fitting and
transformation require no collectives or aggregation component.

See the [library method](../../exaflow/algorithms/fedloom/docs/missing_indicator.md)
for the native interface, missing-value definition, reference comparison,
numerical checks and limitations.

## Integration and validation

Outputs and their `INT` numerical metadata use the existing list-driven output
contract. The caller supplies no count, recipe or variable-selection mode. The
wrapper restores caller source order after native group selection. New columns
can be selected by later steps or by the downstream analysis; only that analysis
defines the response.

Place this step before imputation to retain the original missingness flags.
Placed after imputation, it indicates missingness of the already transformed
columns. This uses the existing request-list execution order, without changing
native pipelines. Existing privacy row checks and downstream masking remain
unchanged. Numerical infinities use HTTP 460; shared execution boundaries retain
error translation and cleanup. No fitted model or cross-request replay is
exposed.
