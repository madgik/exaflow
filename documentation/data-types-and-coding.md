# Data Types, Storage and Variable Coding

This page is the single reference for how Common Data Elements (CDEs) are
stored and how algorithms code them. Every algorithm page links here and adds a
short "Variable types and coding" note for its own inputs.

## Storage

| CDE `type` | Stored as | Values |
| --- | --- | --- |
| `continuous` | `DOUBLE` | Any finite number, within `minValue`/`maxValue` when set. |
| `discrete` | `INTEGER` | Signed 32-bit whole numbers. |
| `binary` | `INTEGER` | Exactly the codes `[0, 1]` in ascending order. |
| `nominal` | `INTEGER` | Positive integer codes starting from `1` declared in `enumerations` (may be sparse). |
| `ordinal` | `INTEGER` | Contiguous ascending codes `1..K` (`K >= 2`) declared in `enumerations`, in rank order. |
| `dataset` (a `nominal` CDE) | `INTEGER` | Positive integer codes starting from `1` per data model. |

- Every categorical CDE has `enumerations` with integer codes (`binary`: `[0, 1]`,
  `ordinal`: contiguous `1..K` with `K >= 2`, `nominal`: positive integers).
  The enumeration `label` carries the readable name (`1` = `Female`). `GET /cdes_metadata`
  returns `enumerations` as an ordered JSON array of `{"code": <int>, "label": <str>}`
  objects so integer codes are preserved across JSON serialization. `visitid` and
  `dataset` stay integer-coded nominal variables. `subjectid` and `subjectcode`
  are `discrete` whole numbers without enumerations, so subject identifiers are
  not published as category levels. Derived nominal columns created by
  preprocessing (`categorical_column_creator`, `kmeans_cluster_creator`) keep
  text category codes (`str`).
- A categorical CDE without enumerations, or with non-integer codes (or
  invalid `[0, 1]` / `1..K` structure on `binary`/`ordinal`), is rejected by the
  exadata-validator and by the worker CSV loader.
- Categorical columns are loaded as nullable integers (`Int32`/`Int64`) without
  converting integer codes back to text inside workers or algorithms.
- Requests name datasets by label (`"datasets": ["EDSD_0", "EDSD_2"]`).
  `GET /datasets`, `GET /datasets_locations` and `GET /datasets_variables`
  return labels. The controller translates each label to the integer code of
  the `dataset` enumeration before it calls the workers, so a dataset label
  must be unique in a data model. Results keep the `dataset` integer code (or
  `"all datasets"` for pooled summaries).
- Filter values on categorical columns and on `dataset` are integers (or strings
  only for derived text columns).
- Parameters that name a level (`positive_class`, `groupA`, `groupB`,
  `category_order`, `visit1`, `visit2`) take integer level codes for stored
  CDEs (for example `1`, `0`), or text codes for derived nominal columns. Scalar
  and list result level fields return native `int` (or `str` for derived text
  columns / `"all datasets"`); JSON object keys (such as `counts`, `ci_info`,
  and classification metric maps) remain strings as required by JSON.
- Workers rebuild their database from the mounted source files at startup.
  Recode and validate those files before upgrading the controller and workers
  together. For rollback, restore the previous release and source files.

## Coding inside algorithms

Variable types are matched exactly: an algorithm slot that asks for `binary` or
`ordinal` never accepts a `nominal` CDE and nothing is converted between
categorical types.

| CDE `type` | Coding as a covariate | Column name |
| --- | --- | --- |
| `continuous`, `discrete` | Used as is. | `var` |
| `binary` | Raw `0.0`/`1.0` column directly from codes `[0, 1]`. | `var[1]` |
| `ordinal` | One float/integer column `code - 1` (`0..K-1` from `1..K`). The model assumes equal spacing between consecutive levels. | `var` |
| `nominal` | One-hot columns. The first level in sorted code order is the reference and is dropped. | `var[code]` |

- A `binary` or `ordinal` covariate with fewer than two distinct observed
  values after filtering (counted across all workers) stops the analysis with a
  clear error such as: `Covariate 'X' has only one observed value (V) after filtering; it cannot be estimated. Remove it or change the filters.` There is
  no warning or silent drop. Nominal covariates are not checked. In
  cross-validation the check runs on the full filtered data before splitting
  it into folds.
- The `positive_class` of a binary outcome or event variable (logistic
  regression, its cross-validation, the binary GLMM and both Cox regressions) is
  always required and must be one of the codes declared for that variable.
  Observations equal to it are coded `1` and all others `0`; nothing is
  inferred from the stored values.
- Level order for `ordinal` variables and for `binary` 0/1 coding comes from
  the declared enumeration order. Workers that declare the same levels in a
  different order make the data model incompatible, and it is not served.
- `subjectid` is a `discrete` whole number and `visitid` is an integer-coded
  nominal variable; the longitudinal transformer's `visit1` and `visit2` take
  integer visit codes (for example `1` for the baseline visit, whose label may be `BL`).

## Checklist for a new data model

1. Give every `nominal`, `ordinal` and `binary` CDE `enumerations` with integer
   codes (`binary`: `[0, 1]`; `ordinal`: contiguous `1..K` with `K >= 2`;
   `nominal`: positive integers from `1`).
1. Recode the CSV values to those codes; keep the readable value as the label.
1. Run the exadata-validator on the data model folder before loading it.
