# Verified Invariants, Subtle Traps & Known Codebase Quirks

- **Scope:** Source-verified edge cases, traps, and existing quirks by
  subsystem. Open only the matching section when debugging or refactoring.

## Discovery, Specifications & Exareme3 Algorithms

- **Direct-subclass-only discovery (`exaflow/__init__.py`):** `__subclasses__()`
  is non-recursive; intermediate base classes silently hide grandchild classes.
- **Leaf-filename UDF key collisions (`exareme3/utils/registry.py`):** Keys hash
  only `func.__module__.split(".")[-1]` (4 base32 chars of SHA-1) + `__qualname__`.
- **Whole-valued float `==` (`exareme3/utils/algorithm.py:_values_equal`):**
  With `identical_results=True`, pairs where both floats satisfy `x.is_integer()`
  compare with exact `==` (zero tolerance); non-whole floats use `rel_tol=1e-9,
  abs_tol=1e-12`; mixed `int`/`float` uses exact `==`.
- **5 agg algorithms skip `identical_results=True`:** `lmm`, `glmm_binary`,
  `glmm_ordinal`, `chi_squared` (6-tuple), `fisher_exact` (4-tuple) return
  `results[0]`.
- **Duplicate class name (`naive_bayes_categorical_cv.py`):** Class is named
  `NaiveBayesCategorical` (same as non-CV); works only because discovery keys on
  `spec.name`.
- **Stale spec enums (`specifications.py`):** `AlgorithmName` omits
  `chi_squared`, `fisher_exact`, `quartiles`; `PreprocessingStepName` lists 5 of
  13 and names K-means `KMEANS_COLUMN_CREATOR = "kmeans_cluster_creator"`.
- **`anova_twoway.py` default mismatch:** `sstype` is `ParameterType.INT` with
  `default="2"` (string).
- **`linear_svm.py`:** Only agg algorithm without Fedloom (local `sklearn` SVC +
  controller average; omits `max_count=1` on `y`).
- **`OutlierWinsorizer` worker state:** `transform_data` stores `_metadata_bounds`
  on `self` so worker `transform_metadata` adds `min`/`max`, while controller
  only promotes `discrete -> continuous`.
- **`extra="forbid"` asymmetry (`specifications.py`):** Omitted on
  `AlgorithmSpecification` and `WorkflowStepSpecification`; enforced on
  `PreprocessingStepSpecification`, `ParameterSpecification`, and output specs.
- **Unused symbols:** `exareme3/utils/fedaverage.py:fed_average`,
  `AlgorithmSpecification.requires_validation_datasets`.

## Controller, WLA and Transports

- **WLA incompatibility `break` (`worker_landscape_aggregator.py:1065`):**
  Finding one incompatible data model on a worker `break`s out of the loop,
  skipping remaining data models on that worker in that pass.
- **Duplicate datasets dropped everywhere (`worker_landscape_aggregator.py`):**
  Any `(data_model, dataset_label)` on `> 1` worker is removed from all workers.
- **Validation-dataset routing gap (`strategy_interface.py:40-44`):**
  `AlgorithmExecutionStrategyI.__init__` builds `_worker_tasks_handlers` from
  `inputdata.datasets` only, ignoring `validation_datasets`.
- **Unvalidated extra `x` (`analysis_request_validator.py:459-464`):** When
  `algorithm_specs.x is None`, uniqueness runs but `_validate_algorithm_inputdata`
  does not reject extraneous `x`.
- **`GET /healthcheck` returns `500` on worker error:** `WLA.healthcheck()`
  raises raw `WorkerClientConnectionError` / `WorkerClientTimeoutException`
  (not in `ERROR_RESPONSES`, translated only in engine).
- **Missing fixed-var enum raises `500` (`analysis_request_validator.py:834`):**
  Raises `ValueError` instead of `BadUserInput` if source variable is missing.
- **Component filter uses `any` (`services/specifications.py:74-76`):** Benign
  while only `AGGREGATION_SERVER` exists; must switch to `all` if a second
  `ComponentType` is added.
- **HTTP vs AMQP admission order:** HTTP validates before slot check (`503`);
  AMQP waits for a slot before semantic validation.
- **`UIDGenerator` 10-digit edge (`uid_generator.py:15-19`):** Emits
  `"1000000000"` once at `999_999_999` before wrapping to `"000000000"`.
- **Empty `str(exc)` (`worker_communication.py`):** `DataModelUnavailable` and
  `DatasetUnavailable` omit `super().__init__(self.message)`.
- **`DType.JSON.to_sql()` (`datatypes.py`):** Raises `KeyError`.
- **`run_analysis:343`:** Hardcodes `127.0.0.1:5100`, wipes piped
  `inputdata.filters` to `None`, and `-p` replaces piped `algorithm.parameters`.

## Worker and DuckDB

- **Privacy log leak & missing unregister on `TypeError` (`udf_service.py:99-103, 323`):**
  `_execute_udf` mutates `kw_args["data"] = data`; `except TypeError` logs
  `kw_args=` (raw DataFrame) and skips `_unregister_aggregation_client`.
- **No unregister on unexpected exceptions (`udf_service.py`):** Only
  `InsufficientDataError`, `FedError`, `BadUserInput`, and
  `AnalysisExecutionError` unregister; others leave peers waiting until timeout
  or `Cleanup`.
- **Empty `required_columns` / `datasets` SQL bugs (`udf_db.py:53-62`):** Empty
  cols quote `["*"]` -> `SELECT "*"`; empty datasets -> `IN ()` syntax error.
- **`GRPC_IP=""` fallback quirk (`worker/__init__.py:36-41`):** Unset `GRPC_IP`
  rendered as `""` keeps `cfg.grpc.ip == ""`, breaking `WorkerInfo` `IPv4Address`.
- **Import-time DuckDB path cache (`worker_info/duckdb_adapter.py:11`):** Caches
  `_duckdb_path` at import, unlike `duck_db_csv_loader.py` and `udf_db.py`
  which read `worker_config.duckdb.path` per call.
- **Startup load failure keeps worker running (`grpc_server.py:121-128`):**
  Catches load errors and serves gRPC with health `"worker" == NOT_SERVING`.
- **Nominal vs binary/ordinal load validation:** `nominal` loads directly as
  `INTEGER` without SQL declared-enum membership checks (only `dataset` checks).
- **Empty `request_id` (`worker/utils/logger.py:38-44`):** `request_id=""` is
  falsy, falling back to positional `args` -> `IndexError`.
- **Unused worker config keys:** `privacy.protect_local_data`,
  `aggregation_server.enabled`.

## Aggregation Server and Lazy Aggregation

- **Zero spare thread headroom (`aggregation_server`):** `MAX_GRPC_CONNECTIONS
  = max_concurrent_experiments * worker_count` leaves no free thread for
  `Configure`/`Cleanup`/`Unregister`/healthcheck when all slots park in
  `Aggregate`.
- **Empty int env vars crash startup (`aggregation_server/__init__.py`):** Blank
  `PORT`, `MAX_GRPC_CONNECTIONS`, or `MAX_WAIT_FOR_AGGREGATION_INPUTS` ->
  `ValueError`.
- **Pre-`Configure` `Cleanup` tombstone:** Unknown `context_id` still writes a
  tombstone (regardless of token), blocking later `Configure` until 24h TTL /
  1024-entry LRU.
- **`Configure` / `Unregister` checks:** `Configure` does not validate
  `num_of_workers >= 1`; `Unregister` ignores `agg_ctx.error`.
- **Client quirks (`aggregation_clients/`):** `BaseAggregationClient` pins DNS
  once via `socket.gethostbyname`; `step=0` is falsy and calls `_next_step()`;
  `Exareme3UDFAggregationClient` ravels 0-D scalars to `(1,)`.
- **Lazy agg silent skips & hoisting:** Closures, `self.__priv`, `async def`,
  lambdas, comprehensions, class `__init__`, and `PreprocessingStep` run eagerly
  without warning; any non-tail local in helper `return` breaks `_LazyTail`;
  non-client `.sum()`/`.min()`/`.max()`/`.union()` hoists to priority 0 and can
  raise before earlier pure lines.

## Fedloom Library

- **Export omissions:** See [algorithms-catalog.md#fedloom-library-inventory](algorithms-catalog.md#fedloom-library-inventory).
- **`KFoldSplitter.split()` buffer reuse (`splitter_kfold.py`):** Yielded arrays
  overwrite on the next fold; copy if keeping across folds.
- **`CategoricalNB.fit()` empty partition (`naive_bayes_categorical.py:152-170`):**
  Skips collectives when `y_arr.size == 0` (retained behavior).
- **`ColumnTransformer._resolve_columns` (`column_transformer.py:175-176`):**
  Single string column name is classified as numerical; pass `[col]` for
  categoricals.
- **`NumpyUnaryAggregationFunction` / `NumpyBinaryAggregationFunction` (`numpy_aggregator.py:226-255`):**
  `__call__` discards `self.compute(...)` return value (binary drops `y`).
- **Offline filter fallback (`inputdata_utils.py`):** `_apply_single_rule` omits
  `"not_in"`.

## Infra, Helm & CI

- **Helm vs runtime RabbitMQ:** Local `controller/config.toml` defaults
  `RABBITMQ_ENABLED="false"`; Helm unconditionally sets `"true"` and requires
  Secret `exaflow-rabbitmq`. `tests/prod_env_tests/deployment_configs/kubernetes_values.yaml`
  still passes ignored `rabbitmq.enabled: true` and omits `namespace`/`federation`.
- **Broken CI script import (`.github/scripts/cgroup_snapshot.py:12`):** Imports
  nonexistent `scripts.ci.report_time_stats` (lives in `.github/scripts/`).
- **Legacy `tasks.py` remnants:** `attach --db` calls MonetDB `mclient`;
  `structure_data` has unused `iterable=["port"]`; `cleanup` builds
  `config_defined_paths` unused.
- **Stale human docs (outside `documentation/context/`):**
  `documentation/algorithms-user-guide.md`, `kubernetes/DevDeployment.md`, and
  `kubernetes/docs/ClusterInstallWithMicrok8s.md` contain pre-refactor
  instructions; prefer this wiki and source code.
