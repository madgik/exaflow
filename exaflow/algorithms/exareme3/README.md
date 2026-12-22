# Exareme3 Algorithms- Author Guide

## Domain layout

Runtime modules are grouped by domain, not base class. Reports and transformations
that concern the same domain live together; CV wrappers stay beside their models.
`PreprocessingStep` inheritance identifies steps, and recursive discovery exposes
all of them through `exaflow.exareme3_preprocessing_step_classes` and
`GET /specifications/preprocessing`.

| Preprocessing step | Module |
| --- | --- |
| Missing values handler | [missing_values/missing_values_handler.py](missing_values/missing_values_handler.py) |
| Outlier winsorizer | [outliers/outlier_winsorizer.py](outliers/outlier_winsorizer.py) |
| Nominal column creator | [feature_engineering/nominal_column_creator.py](feature_engineering/nominal_column_creator.py) |
| Binary column creator | [feature_engineering/binary_column_creator.py](feature_engineering/binary_column_creator.py) |
| Longitudinal transformer | [longitudinal/longitudinal_transformer.py](longitudinal/longitudinal_transformer.py) |
| K-means cluster creator | [cluster/kmeans_cluster_creator.py](cluster/kmeans_cluster_creator.py) |
| PCA column creator | [decomposition/pca_column_creator.py](decomposition/pca_column_creator.py) |
| Standard scaler | [feature_engineering/standard_scaler.py](feature_engineering/standard_scaler.py) |
| Asinh transformer | [feature_engineering/asinh_transformer.py](feature_engineering/asinh_transformer.py) |
| Square-root transformer | [feature_engineering/sqrt_transformer.py](feature_engineering/sqrt_transformer.py) |
| Log1p transformer | [feature_engineering/log1p_transformer.py](feature_engineering/log1p_transformer.py) |
| Min-max scaler | [feature_engineering/minmax_scaler.py](feature_engineering/minmax_scaler.py) |
| Max-absolute scaler | [feature_engineering/maxabs_scaler.py](feature_engineering/maxabs_scaler.py) |

Outlier reporting reuses `OutlierWinsorizer.validate_outlier_folds()`
from `outliers/outlier_winsorizer.py`. K-means owns its replay models and
fingerprint helpers in `cluster/kmeans.py`; the cluster column creator imports
them there. PCA owns its response and recipe models and result helpers in
`decomposition/pca.py`; its column creator imports the recipe model there.
Related modules can depend directly on the module that owns the
behavior. Shared metadata transformations live in `utils/metadata.py`; base
contracts remain in `utils/`. Fedloom owns statistical computations.

Scaffolding defaults new runtime placement to the Fedloom family, unless a
known domain mapping or `--runtime-domain` specifies otherwise. Existing wrappers
are resolved recursively; duplicate filenames are rejected.

## Core contracts (what every algorithm relies on)

- Base class: `exaflow/algorithms/exareme3/utils/algorithm.py` -> `Algorithm`

  - Each algorithm must implement `@classmethod get_specification()` and return a
    `AlgorithmSpecification` (see `exaflow/algorithms/specifications.py`).
  - Constructor receives `engine`, `inputdata`, and optional `parameters`.
  - Use `self.run_local_udf(func=..., kw_args=...)` to execute UDFs on workers.
  - `self.run_local_udf(..., identical_results=True)` enforces that all worker
    responses match recursively and returns the first result. Dictionary keys,
    sequence lengths and order, and non-float values must match exactly. Two
    whole-valued floats also compare exactly; other float pairs use relative
    tolerance `1e-9` and absolute tolerance `1e-12`. Mixed integer/float pairs use
    exact numeric equality. Matching NaNs and matching infinities are accepted.
    Whole-valued continuous statistics follow the exact comparison rule even at
    magnitudes where numerical rounding can produce different whole values.
  - Global step contract (`Algorithm.run`): it only has direct access to the
    preprocessed `inputdata` and algorithm `parameters`; it does not directly
    access worker dataframes or metadata.
  - Override `add_dataset_variable` (default `False`) to include the dataset
    column.
  - A UDF that masks small groups itself opts out of the minimum-row check where
    it is registered: `@exareme3_udf(check_min_rows=False)`. The worker checks
    the rows immediately before calling a UDF that enables the check.
  - Missing-value handling is modeled as preprocessing (`missing_values_handler`)
    with a per-variable `strategies` map
    (`drop`, `mean`, `median`, `most_frequent`, `constant`), instead of a
    hardcoded algorithm property.
  - For categorical variables using `constant`, `fill_values[var]` must be one
    of the metadata enum codes for that variable.
  - For `mean`/`median`/`most_frequent`, if a worker has only missing values for
    a selected variable, preprocessing raises `InsufficientDataError` so that
    worker can be skipped (instead of injecting zeros).

- PreprocessingStep base class: `exaflow/algorithms/exareme3/utils/preprocessing_step.py` -> `PreprocessingStep`

  - Each preprocessing step must implement `@classmethod get_specification()` and return a
    `PreprocessingStepSpecification` (see `exaflow/algorithms/specifications.py`).
  - Constructor accepts only `params`.
  - Validation and transforms are explicit contracts:
    - `validate_params(inputdata=..., metadata=...)`
    - `transform_inputdata_variables(x=..., y=...)`
    - `transform_metadata(metadata=...)`
    - `transform_data(data=...)`

- Input payloads:

  - `inputdata` is the Pydantic model in
    `exaflow/algorithms/utils/inputdata_utils.Inputdata`.
  - `metadata` is `dict[var] -> {type: str, enumerations: dict[int, str] | None}`,
    where `type` is a `StatType` string; `CATEGORICAL_STAT_TYPES` in
    `exaflow.datatypes` lists the categorical ones. Categorical variables (`nominal`,
    `ordinal`, `binary`, `dataset`, `visitid`, and derived nominal columns
    created by preprocessing) are stored as integers (`binary`: `[0, 1]`,
    `ordinal`: contiguous `0..K-1`, `nominal`: positive integers) and reach
    algorithms natively as nullable integer columns (`Int32`/`Int64`, with
    `pd.NA`/`None` for missing) without text conversion; `subjectid` is a
    `discrete` integer without enumerations. Parameters naming a level take
    integer codes. See
    [CDE Types, Storage, and Coding](../../../documentation/api-specification.md#cde-types-storage-and-coding).
  - `parameters` is a plain dict validated against the specification.

## Specifications

- Prefer using the enums and models from `exaflow/algorithms/specifications.py`
  to build the specification objects. A common pattern is:

  - `from exaflow.algorithms import specifications as specs`
  - `return specs.AlgorithmSpecification(...)`

## Discovery and loading

- The controller discovers Exareme3 algorithms/preprocessing_steps by importing the
  modules under `EXAREME3_ALGORITHM_FOLDERS` and collecting subclasses of the
  base classes.

- Class maps are keyed by the specification name:

  - `exaflow.exareme3_algorithm_classes[AlgorithmSpecification.name] -> class`
  - `exaflow.exareme3_preprocessing_step_classes[PreprocessingStepSpecification.name] -> class`

## UDFs, registry, and aggregation

- Decorate worker UDFs with `@exareme3_udf(...)` in
  `exaflow/algorithms/exareme3/utils/registry.py`.

  - UDF registry keys are stable and derived from `__qualname__` + module.
  - Duplicate keys for different callables raise to avoid ambiguity.
  - `with_aggregation_server=True` injects an `agg_client` argument.
  - In local UDF steps, `metadata` is passed by the system only if the UDF
    function includes `metadata` in its parameters.

- Aggregation client contract:

  - Protocol: `AggregationClient` in `exaflow/algorithms/fedloom/utils/agg_client.py`;
    the worker injects `Exareme3UDFAggregationClient`
    (`exaflow/aggregation_clients/exareme3_udf_aggregation_client.py`).
  - `agg_client.sum/min/max(...)` return numpy arrays; convert to lists for JSON.

- Lazy aggregation (now default for aggregation UDFs):

  - `exareme3_udf(with_aggregation_server=True)` enables lazy aggregation.
    The worker applies `lazy_agg` from `exaflow/worker/exareme3/lazy_aggregation`.
  - Disable batching with `enable_lazy_aggregation=False`.

## Preprocessing and metadata helpers

- Metadata validation: `metadata_utils.validate_metadata_vars` (requires
  `type`), `validate_metadata_enumerations` (requires `enumerations`).
- Variable checks: `validation_utils` has `require_dependent_var`,
  `require_covariates`, and exact-count variants.
- Dummy encoding: use `preprocessing.get_dummy_categories` with
  `run_local_udf_func=self.run_local_udf` to collect categories, then
  `metrics.build_design_matrix` inside UDFs.
- Preprocessing contract:
  - `PreprocessingStep.required_input_variables()` returns extra columns that
    must be loaded by workers before UDF execution.
  - Default implementation returns `[]`; override it for steps that need
    system columns outside user-selected `x`/`y`.
  - `LongitudinalTransformer.required_input_variables()` returns
    `[dataset, subjectid, visitid]`, so worker UDF loading can include the
    longitudinal keys explicitly.
  - Controller preprocessing orchestration follows the request list order and applies:
    `validate_params -> transform_inputdata_variables -> transform_metadata`.
  - Worker preprocessing applies runtime transforms in the same request order via
    `transform_data_and_metadata(data, metadata)`.

## Longitudinal notes

- Longitudinal preprocessing validates `diff` strategies against the provided
  metadata (categorical variables cannot use `diff`).
- `transform_inputdata_variables()` returns transformed `x`/`y` names; the
  strategy rebuilds a new `Inputdata` with `model_copy(...)`.

## Cross-validation utilities

- `crossvalidation.kfold_indices` yields train/test index arrays for K-folds.
- `crossvalidation.split_dataframe` yields `(train_df, test_df)` pairs.

## Patterns to follow

- Validate input variables and metadata at the start of `run()`.
- Keep UDF inputs minimal (only the columns you use).
- Prefer `self.run_local_udf(...)` for worker dispatch instead of direct engine access.
- When using aggregation, aggregate numpy arrays and convert to lists before
  returning to stay JSON-serializable.
- Follow the [minimum-row rules](../../../AGENTS.md#preprocessing-minimum-row-checks)
  when overriding `check_min_rows` on a preprocessing step class.
