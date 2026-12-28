# Algorithm, Preprocessing, Specification & Error Contracts

- **Scope:** Contracts for Exareme3 discovery, `@exareme3_udf`, `Algorithm`,
  `PreprocessingStep` & declared `outputs`, `specifications.py` + UI copy rules,
  output signing/replay, and application error translation.
- **Key files:** `exaflow/__init__.py`, `exaflow/algorithms/specifications.py`,
  `exaflow/algorithms/utils/output_specifications.py`,
  `exaflow/algorithms/exareme3/utils/{algorithm,preprocessing_step,registry,error_translation,covariate_encoding,positive_class,stat_types,metadata,metadata_enums}.py`,
  `exaflow/utils.py`.

## Discovery & `@exareme3_udf` Registry

- **Recursive discovery (`exaflow/__init__.py`):** Imports all `*.py` under
  comma-separated `EXAREME3_ALGORITHM_FOLDERS` (default
  `exaflow/algorithms/exareme3`), skipping `__init__.py`, `__pycache__`, `docs`.
  Non-package files cache in `_MODULES_BY_ABSPATH` under synthetic SHA-1 names
  to stay idempotent.
- **Direct-subclass-only invariant:** `exareme3_algorithm_classes` and
  `exareme3_preprocessing_step_classes` use `__subclasses__()` non-recursively,
  keyed by `cls.get_specification().name`. Never insert an intermediate base
  class.
- **`@exareme3_udf` (`exareme3/utils/registry.py`):**
  `key = f"{qualname_with__}_{4_char_base32_sha1(leaf_module_name)}"`;
  duplicate keys for distinct callables raise `ValueError`. Defaults:
  `with_aggregation_server=False`, `enable_lazy_aggregation=with_aggregation_server`,
  `check_min_rows=True` (`min_rows_check_required` also returns `True` for
  unknown keys). Worker injects `data` always, `metadata` iff in signature, and
  `agg_client` iff required and in signature.

## `Algorithm` Base Contract (`exareme3/utils/algorithm.py`)

- Keyword-only `__init__(*, engine, logger, inputdata, x=None, y=None,
  metadata=None, parameters=None)`.
- Properties/helpers: `inputdata`, `x`, `y`, `metadata`,
  `add_dataset_variable` (default `False`), `get_parameter(name, default=None)`
  (raw, uncoerced), `run_local_udf(func, kw_args, identical_results=...)`.
- **`identical_results=True` (`_values_equal`):** Both NaN -> equal; dicts ->
  exact keys + recursive; lists/tuples -> same len + recursive; **two
  whole-valued floats (`x.is_integer()`) -> exact `==` (zero tolerance)**;
  other floats -> `math.isclose(..., rel_tol=1e-9, abs_tol=1e-12)` (`±inf`
  matches); mixed `int`/`float` -> exact `==`.
- `run()` returns a Pydantic model serialized via `model_dump_json()`.

## `PreprocessingStep` Contract and Declared `outputs`

### Base Class (`exareme3/utils/preprocessing_step.py`)

- Keyword-only `__init__(*, variables: List[str], params: Dict[str, object])`.
- `row_effect`: `PRESERVE` (default), `FILTER`, or `RESHAPE`.
- Hooks/properties: `get_specification()`, `required_input_variables()` (extra
  system columns like `[dataset, subjectid, visitid]`), `check_min_rows`
  (default `False`), `updated_variables` (default `[]`), `validate_params`,
  `transform_variables`, `transform_metadata`, `transform_data`.
- **Aggregation-aware steps:** Declare `components=[ComponentType.AGGREGATION_SERVER]`,
  put an explicit `agg_client` param on `transform_data()` (no `**kwargs`), and
  keep base `transform_data_and_metadata()`.
- Steps own the loaded UDF DataFrame and may mutate/return it directly (never
  writes back to DuckDB).

### Declared `outputs` (`exaflow/algorithms/utils/output_specifications.py`)

`outputs = PreprocessingOutputsSpecification(new_column_names_param=..., columns=[...])`:

- **Width per column spec:** default `1`; `column_count_from_variables=True` ->
  `len(variables)`; `column_count_param` -> `len(params[p])` if `multiple=True`,
  else positive int value (accepts integral `float` via `is_integer()`).
- **Categorical outputs** require `enumerations` and emit 1-based `{1: cat1, ...}`:
  - `DICT_KEYS`: ordered keys of `source_parameter_name` dict + optional
    `additional_value_parameter_name`.
  - `PREFIXED_RANGE`: `[f"{prefix}{i}" for i in range(1, count + 1)]`.
- **Numerical outputs** require `enumerations=None`. Optional unset fields
  serialize as `null`. Both controller and worker validate via
  `validate_output_collisions()` and `validate_output_metadata()`.

## Specifications Schema & UI Copy Rules (`exaflow/algorithms/specifications.py`)

- Import as `from exaflow.algorithms import specifications as specs`; omit
  explicit optional `None` kwargs.
- Prefer typed spec validation (`dict_keys_enums`, `dict_values_enums`,
  `dict_values_type`, `INPUT_VAR_CDE_ENUMS`, `FIXED_VAR_CDE_ENUMS`,
  `INPUT_VAR_NAMES`, `variable_coverage_parameter`, `min`/`max`) over ad-hoc
  checks in `run()`.
- Key validators: `INPUT_VAR_CDE_ENUMS` requires `len(source) == 1`, `source[0]
  in ["x", "y"]`, `multiple=False`, linked slot `max_count <= 1`.
  `ParameterType.DICT` cannot mix with other types and forbids `enums`.
- **UI copy rules:**
  - `label`: compact standard name (`"Logistic Regression"`, `"K-means"`).
  - `desc`: 1 concise sentence for algorithm/step; parameter `desc` says what
    the setting controls without repeating options/defaults/bounds/shape (no
    parameter-level `documentation`).
  - `documentation` (parent): formulas, defaults, ranges, options, assumptions,
    outputs, careful reference anchors (`"aligned with"` / `"methodology
    consistent with"`).
  - Input labels: human-readable (`"Outcome"`, `"Covariates"`, `"Features"`),
    not `x`/`y`/`var`.
  - **No platform jargon:** never mention `Exaflow`, `Fedloom`, `exareme`,
    `MIP`, `worker`, `engine`, `federated implementation`, or
    `aggregation-server-backed`.

## Output Signing & Replay Contracts

- **Primitive (`exaflow/utils.py`):** Canonical JSON (`sort_keys=True,
  separators=(",", ":"), allow_nan=False`) + `HMAC-SHA256` keyed by controller
  `output_signing_key` (`SecretBytes`, `>= 32` decoded bytes; key provisioning:
  [config-and-deployment.md#controller-output-signing-output_signing_key](config-and-deployment.md#controller-output-signing-output_signing_key)).
- **K-means replay (signed, local apply):** `kmeans.py` signs
  `KMeansReusablePreprocessing` (`purpose = b"exaflow.kmeans.replay\0"`,
  6-decimal centers with `-0.0 -> 0.0`, `k`, `enumeration_prefix`, SHA-256
  `input_fingerprint`). `KMeansClusterCreator.validate_params` verifies on
  controller (`BadUserInput` on failure); replay runs with `check_min_rows =
  False`.
- **PCA recipe (unsigned, re-fit):** `pca.py` emits unsigned variable/`PC#`
  choices only; `PCAColumnCreator` always re-fits with `check_min_rows = True`.

## Application Error Translation

Fedloom raises `FedError` subclasses + `FedErrorReason`
([library guide](../../exaflow/algorithms/fedloom/AGENTS.md#exceptions-and-diagnostics)).
Every consumed reason MUST have an explicit `(exception_type,
message_or_KEEP_MESSAGE)` entry in `_TRANSLATIONS` inside
`exaflow/algorithms/exareme3/utils/error_translation.py` (unmapped -> `KeyError`).

| Target | Policy Rule | Client Surface |
| --- | --- | --- |
| `BadUserInput` | Violated prerequisite user can fix (inputs, filters, params, observed levels/counts) | HTTP `460` / AMQP `BadUserInput` |
| `AnalysisExecutionError` | Recognized computational failure without user fault (non-convergence, nonfinite Cox/K-means/scaler stats) | HTTP `462` / AMQP `AnalysisExecutionError` |
| `InsufficientDataError` | Privacy threshold (`OUTLIER_OBSERVATIONS_INSUFFICIENT`) | Skips worker; HTTP `461` generic message if all skip |
| `ValueError` / `TypeError` / `RuntimeError` | Internal contract/integration bug (unfitted model, wrong internal shape, nonnumeric transformer output) | HTTP `500` / internal logs |

1. Pick policy by `FedErrorReason` (never by exception class, phase, or message
   text); split distinct policies into distinct reasons.
1. Use `KEEP_MESSAGE` on client-visible targets only when library text is safe
   and actionable; never expose raw data.
1. Translation runs only at shared boundaries (`udf_service.py`,
   `analysis_service.py`, `strategies.py`: `raise translate_fedloom_error(exc)
   from exc`).
1. Contract guard:

```bash
uv run pytest -q \
  tests/standalone_tests/test_fedloom_exception_convention.py \
  tests/standalone_tests/exareme3/test_error_translation.py
```

## Shared Runtime Helpers (`exareme3/utils/`)

- `stat_types.py`: `require_stat_type`, `declared_levels`, `require_declared_level`.
- `positive_class.py`: `require_binary_positive_class`,
  `require_outcome_positive_class`, `encode_positive_class`.
- `covariate_encoding.py`: `build_covariate_transformer`.
- `metadata.py` / `metadata_enums.py`: `promote_discrete_variables_to_continuous`,
  `add_ordered_enums`, `enforce_enum_order`, `get_enum_codes`.
- Domain commons: `mixed_effects/mixed_effects_common.py`,
  `naive_bayes/naive_bayes_common.py`.
