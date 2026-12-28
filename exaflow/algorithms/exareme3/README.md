# Exareme3 Algorithms — Author Guide

Concise runtime quick-reference beside the code. For complete contracts,
specification validators, error translation policies, and the full 30-algorithm
inventory, see
[`documentation/context/algorithms-contracts.md`](../../../documentation/context/algorithms-contracts.md)
and
[`documentation/context/algorithms-catalog.md`](../../../documentation/context/algorithms-catalog.md).

## Domain layout

Runtime modules are grouped by statistical domain, not base class. Reports and
transformations for the same domain live together; CV wrappers stay beside
their models. Never create a generic `preprocessing/` folder: `PreprocessingStep`
inheritance and recursive discovery expose all steps via
`exaflow.exareme3_preprocessing_step_classes` and
`GET /specifications/preprocessing`.

| Preprocessing step | Module | `check_min_rows` | Aggregation server |
| --- | --- | --- | --- |
| Missing values handler | [missing_values/missing_values_handler.py](missing_values/missing_values_handler.py) | `False` | No |
| Longitudinal transformer | [longitudinal/longitudinal_transformer.py](longitudinal/longitudinal_transformer.py) | `False` | No |
| Outlier winsorizer | [outliers/outlier_winsorizer.py](outliers/outlier_winsorizer.py) | `False` | No |
| Nominal column creator | [feature_engineering/nominal_column_creator.py](feature_engineering/nominal_column_creator.py) | `False` | No |
| K-means cluster creator | [cluster/kmeans_cluster_creator.py](cluster/kmeans_cluster_creator.py) | `self._centers is None` | Yes |
| PCA column creator | [decomposition/pca_column_creator.py](decomposition/pca_column_creator.py) | `True` | Yes |
| Standard scaler | [feature_engineering/standard_scaler.py](feature_engineering/standard_scaler.py) | `True` | Yes |
| Min-max scaler | [feature_engineering/minmax_scaler.py](feature_engineering/minmax_scaler.py) | `True` | Yes |
| Max-absolute scaler | [feature_engineering/maxabs_scaler.py](feature_engineering/maxabs_scaler.py) | `True` | Yes |
| Robust scaler | [feature_engineering/robust_scaler.py](feature_engineering/robust_scaler.py) | `True` | Yes |
| Asinh transformer | [feature_engineering/asinh_transformer.py](feature_engineering/asinh_transformer.py) | `False` | No |
| Square-root transformer | [feature_engineering/sqrt_transformer.py](feature_engineering/sqrt_transformer.py) | `False` | No |
| Log1p transformer | [feature_engineering/log1p_transformer.py](feature_engineering/log1p_transformer.py) | `False` | No |

Related modules may depend directly on the module that owns a contract (e.g.,
`OutlierReport` reuses `OutlierWinsorizer.validate_outlier_folds()`,
`KMeansClusterCreator` imports replay models/fingerprinting from
`cluster/kmeans.py`, and `PCAColumnCreator` imports the recipe model from
`decomposition/pca.py`). Shared runtime helpers live in `utils/`; statistical
computations live in [`exaflow/algorithms/fedloom/`](../fedloom/AGENTS.md).

Scaffolding defaults runtime placement to the Fedloom family unless a known
domain mapping or `--runtime-domain` overrides it. Existing wrappers are
resolved recursively; duplicate leaf filenames across domains are rejected.

## Core contracts

### `Algorithm` (`exaflow/algorithms/exareme3/utils/algorithm.py`)

- Implement `@classmethod get_specification() -> AlgorithmSpecification`
  (`from exaflow.algorithms import specifications as specs`).
- Inherit directly from `Algorithm` (`exaflow/__init__.py` collects direct
  `__subclasses__()` only).
- Constructor is keyword-only:
  `__init__(*, engine, logger, inputdata, x=None, y=None, metadata=None, parameters=None)`.
- `run(self)` has access to `self.inputdata`, `self.x`, `self.y`,
  `self.metadata`, and `self.get_parameter(...)`, and returns a Pydantic model.
- Override `add_dataset_variable` (default `False`) to include `"dataset"` in
  the worker SQL query.
- Dispatch UDFs via `self.run_local_udf(func=..., kw_args=..., identical_results=...)`:
  - `identical_results=True` recursively checks all worker responses match and
    returns `results[0]`. Dict keys, sequence lengths/order, non-floats, mixed
    `int`/`float`, and pairs of whole-valued floats (`x.is_integer()`) compare
    with exact `==`; other float pairs use `rel_tol=1e-9, abs_tol=1e-12`
    (matching NaNs and `±inf` accepted).

### `PreprocessingStep` (`exaflow/algorithms/exareme3/utils/preprocessing_step.py`)

- Inherit directly from `PreprocessingStep` and implement
  `@classmethod get_specification() -> PreprocessingStepSpecification`.
- Constructor is keyword-only: `__init__(*, variables: List[str], params: Dict[str, object])`.
- Set `row_effect` (`PRESERVE`, `FILTER`, or `RESHAPE`), `updated_variables`
  (in-place modified columns), and `spec.outputs` (new columns).
- Override `@classmethod required_input_variables()` when system columns
  outside user-selected variables are needed (e.g., `[dataset, subjectid,
  visitid]` for `LongitudinalTransformer`).
- Explicit hooks:
  - `validate_params(*, inputdata, metadata)` (controller validation)
  - `transform_variables(*, variables)`
  - `transform_metadata(*, metadata)`
  - `transform_data(*, data[, agg_client])`
- Aggregation-aware steps declare `components=[ComponentType.AGGREGATION_SERVER]`,
  add an explicit `agg_client` parameter on `transform_data()` (never
  `**kwargs`), and use the base `transform_data_and_metadata()` implementation.
- Follow the [minimum-row rules](../../../AGENTS.md#preprocessing-minimum-row-checks)
  when overriding `check_min_rows`. Every step other than
  `missing_values_handler` must produce complete (non-NA) values in its created
  or updated columns.

### Input payloads & integer CDE coding

- `inputdata` is `exaflow.algorithms.utils.inputdata_utils.Inputdata`
  (`datasets`/`validation_datasets` already translated to integer codes).
- `metadata` maps `var -> {"code", "label", "type", "enumerations": dict[int, str] | None, ...}`,
  where `type` is a `StatType` string (`continuous`, `discrete`, `nominal`,
  `ordinal`, `binary`).
- Categorical variables (`nominal`, `ordinal`, `binary`, `dataset`, `visitid`,
  and derived nominal columns) arrive natively as nullable integer columns
  (`Int32`/`Int64`, with `pd.NA` for missing) without text conversion;
  `subjectid` is `discrete` without enumerations. Level parameters take native
  integer codes. See
  [CDE Types, Storage, and Coding](../../../documentation/api-specification.md#cde-types-storage-and-coding).

## UDFs, registry & lazy aggregation

- Decorate worker UDFs with `@exareme3_udf(...)` (`utils/registry.py`):
  - Registry key hashes leaf module filename + `__qualname__`; duplicate keys
    for distinct callables raise `ValueError`.
  - `with_aggregation_server=True` injects `agg_client` (if in signature) and
    enables `lazy_agg` AST batching by default (`enable_lazy_aggregation=False`
    disables batching).
  - `check_min_rows=True` (default) enforces `minimum_row_count` before UDF
    execution; opt out (`check_min_rows=False`) only when masking small groups
    inside the UDF.
  - `metadata` is injected only if `"metadata"` appears in the UDF signature.
- `agg_client` conforms to Fedloom `AggregationClient` (`sum`/`min`/`max`/`union`,
  backed by `Exareme3UDFAggregationClient`); preprocessing steps receive raw
  `agg_client` without lazy wrapping.

## Shared utilities (`exaflow/algorithms/exareme3/utils/`)

- `stat_types.py`: `require_stat_type`, `declared_levels`,
  `require_declared_level`.
- `positive_class.py`: `require_binary_positive_class`,
  `require_outcome_positive_class`, `encode_positive_class`.
- `covariate_encoding.py`: `build_covariate_transformer` (nominal dummies ->
  binary `0/1` -> ordinal `0..K-1` -> numerical passthrough, plus cross-worker
  observed-variation checks on binary/ordinal covariates).
- `metadata.py`: `promote_discrete_variables_to_continuous`.
- `metadata_enums.py`: `add_ordered_enums`, `enforce_enum_order`,
  `get_enum_codes`.
- `error_translation.py`: centralized `_TRANSLATIONS` mapping from
  `FedErrorReason` to application exception + policy message (do not add ad-hoc
  `FedError` catches in wrappers).
- `exaflow/algorithms/utils/output_specifications.py`: `resolve_output_metadata`,
  `validate_output_collisions`, `validate_output_metadata`.
- Cross-validation uses Fedloom `CrossValidator`, `KFoldSplitter`, and scorers
  under `exaflow/algorithms/fedloom/model_selection/cross_validation/`.
