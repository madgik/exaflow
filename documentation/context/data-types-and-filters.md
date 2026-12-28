# CDE Types, Integer Coding, Filters & Validation

- **Scope:** `StatType`, `DType`, native integer coding, DuckDB CSV loader, WLA
  compatibility, Arrow/nullable pandas, QueryBuilder filters, and offline
  validation.
- **Key files:** `exaflow/datatypes.py`, `exaflow/column_names.py`,
  `exaflow/data_filters.py`, `exaflow/worker_communication.py`,
  `exaflow/worker/utils/duck_db_csv_loader.py`,
  `exaflow/algorithms/utils/pandas_utils.py`,
  `exaflow/algorithms/exareme3/utils/{metadata_enums,stat_types,covariate_encoding}.py`.

## `StatType` & Storage `DType`

CDEs carry a single `type` (`exaflow.datatypes.StatType`) — no `sql_type`,
`isCategorical`, or legacy `"numerical"` type:

| `StatType` | Group | `DType.from_cde` | DuckDB SQL | `validate_enumeration_codes` Rules |
| --- | --- | --- | --- | --- |
| `continuous` | `NUMERICAL_STAT_TYPES` | `DType.FLOAT` | `DOUBLE` | No enumerations |
| `discrete` | `NUMERICAL_STAT_TYPES` | `DType.INT` | `INTEGER` | No enumerations; integer bounds only in validator |
| `binary` | `CATEGORICAL_STAT_TYPES` | `DType.INT` | `INTEGER` | Non-empty; exact `[0, 1]` in order |
| `ordinal` | `CATEGORICAL_STAT_TYPES` | `DType.INT` | `INTEGER` | Non-empty; contiguous ascending `0..K-1`, `K >= 2` |
| `nominal` | `CATEGORICAL_STAT_TYPES` | `DType.INT` | `INTEGER` | Non-empty; unique signed int32 `>= 1` (gaps allowed) |

System columns (`exaflow/column_names.py`) & coding rules:

- **`dataset` (`DATASET_COL`):** `nominal` `1..N` with unique readable labels
  (`"EDSD_0"`). API requests (`datasets`, `validation_datasets`) and metadata
  routes (`/datasets*`) use **labels**; controller translates labels -> int
  codes via `dataset_codes()` before building `Inputdata`. Filters on `dataset`
  or any categorical CDE use **integer codes**.
- **`visitid` (`VISIT_ID_COL`):** `ordinal` `0..K-1` (`visit1`/`visit2` take
  integer codes; readable labels live in enumerations).
- **`subjectid` (`SUBJECT_ID_COL`) / `subjectcode`:** `discrete` whole numbers
  without enumerations.
- **Derived categorical columns** (`nominal_column_creator`,
  `kmeans_cluster_creator`): `nominal` `1..K` stored as nullable `Int64`.
- **Code type guard:** `is_integer_code(c)` requires `isinstance(c, int) and not
  isinstance(c, bool)` in `[-2147483648, 2147483647]`.
- **`DType` SQL map:** `INT -> "INT"`, `FLOAT -> "DOUBLE"`, `STR ->
  "VARCHAR(500)"`, `BINARY -> "BLOB"` (`DType.JSON.to_sql()` raises `KeyError`).

## End-to-End Integer Code & Order Preservation

1. **CSV -> DuckDB (`duck_db_csv_loader.py`):** Reads `binary`/`ordinal` as
   `VARCHAR` and validates via SQL `regexp_full_match(col, '-?[0-9]+')` + range
   check (`error()` on mismatch). Reads `nominal` directly as `INTEGER` (checks
   undeclared codes only for `dataset`). Rejects duplicate `dataset` labels or
   same `dataset` code across CSVs.
1. **Worker -> Controller (`worker.proto` & `GET /cdes_metadata`):**
   `CommonDataElement.enumerations` travels as `repeated Enumeration {int32 code,
   string label}` (tag `6`). `GET /cdes_metadata` emits ordered
   `[{"code": int, "label": str}]` arrays.
1. **Controller -> Worker (`metadata_enums.py`):** JSON `system_args` stringifies
   dict keys, so `add_ordered_enums()` attaches `ordered_enums: list[int]` and
   worker `enforce_enum_order()` restores int keys in declared order.
1. **DuckDB -> Arrow -> pandas (`pandas_utils.py`):** Maps `pa.int32 ->
   pd.Int32Dtype()`, `pa.int64 -> pd.Int64Dtype()` so missing codes stay `pd.NA`
   without float widening.
1. **Parameters & results:** Level params (`positive_class`, `groupA`/`groupB`,
   `category_order`, `visit1`/`visit2`) take native `int`s; non-key outputs stay
   `int`; JSON object keys stringify per JSON syntax.

## WLA Metadata Compatibility Rules

During refresh (`worker_landscape_aggregator.py`, `worker_communication.py`):

1. **Global dataset code/label bijection:** Any `dataset.code <-> dataset.label`
   conflict across workers drops the entire data model.
1. **Per-model CDE equality (`CommonDataElements.__eq__`):** Identical variable
   keys and `(code, label, type, min, max)` required:
   - `binary` & `ordinal`: exact `code -> label` dict **and** identical
     declaration key order (`list(a) == list(b)`). Mismatch drops the model.
   - `nominal`: exact `code -> label` dict (order ignored).
   - `dataset` CDE exception (`_are_equal_dataset_cdes`): workers may hold
     different subsets if overlapping codes match labels and no label maps to
     two codes.
1. **Duplicate datasets:** Any `(data_model, dataset_label)` reported by `> 1`
   worker is **dropped from all workers** (`len(workers) == 1`).
1. **Incomplete metadata:** Missing `cdes` or `attributes` drops that model.

## Slot Matching & Algorithm Coding

- **Strict 1-to-1 `StatType` matching:** Slots declare explicit `List[StatType]`.
  `nominal` never satisfies `binary`/`ordinal`. Categoricals without
  enumerations are rejected.
- **Outcomes:** `logistic_regression*` accept `binary`/`ordinal`/`nominal`
  (one-vs-rest via required int `positive_class`); `glmm_binary` & both Cox
  models require `binary` + `positive_class`; `glmm_ordinal` requires `ordinal`
  (optional `category_order` must match declared order); `fisher_exact` requires
  `binary` on both `x` and `y`.
- **Covariates (`exareme3/utils/covariate_encoding.py`):** Used by all 9
  regression/survival/mixed-effects algorithms. Design matrix order: **nominal
  dummies** (`OneHotEncoder`, first sorted level reference, `var[level]`) ->
  **binary** (`0.0/1.0`, `var[1]`) -> **ordinal** (`0..K-1`, `var`) ->
  **numerical** (`Passthrough`). Binary/ordinal covariates require `>= 2`
  distinct observed values across workers (and per CV train fold), else
  `BadUserInput` without exposing values.

## Filter Grammar & SQL Translation (`exaflow/data_filters.py`)

jQuery QueryBuilder dicts: group `{"condition": "AND"|"OR", "rules": [...]}`
(non-empty) or leaf `{"id": col, "operator": op, "value": val}`.

- **12 operators:** comparisons (`equal`, `not_equal`, `less`, `greater`,
  `less_or_equal`, `greater_or_equal` -> single scalar); ranges (`between`,
  `not_between` -> 2-item scalar list); membership (`in`, `not_in` -> non-empty
  scalar list); nulls (`is_null`, `is_not_null` -> `None`). Rejects `bool`,
  non-finite `float`, `\x00`.
- **SQL safety:** Double-quotes identifiers (`"` doubled) and binds all values
  via `?`. `validate_filter` matches values against `DType.from_cde` (`FilterError`
  -> HTTP `400`).
- **Offline parity:** `NominalColumnCreator` supports all 12 ops (excluding
  nulls from `not_equal`/`not_between`/`not_in`); `inputdata_utils.py` pandas
  fallback omits `not_in`.
- **Offline CLI validation:** See
  [`exadata-validator/AGENTS.md`](../../exadata-validator/AGENTS.md) for
  `CDEsMetadata.json` + DuckDB CSV checks (`TRY_CAST(dataset AS INTEGER)`
  uniqueness, finite JSON bounds, longitudinal `(subjectid, visitid)` pairs,
  exit codes `0`/`64`/`65`/`66`).
