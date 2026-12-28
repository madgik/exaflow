# Worker Execution, Lazy Aggregation & Aggregation Server

- **Scope:** Worker startup & DuckDB reload, 12-stage `RunUdf` pipeline,
  4-phase Lazy Aggregation AST rewriter, and Aggregation Server state machine &
  clients.
- **Key files:** `exaflow/worker/{grpc_server,healthcheck}.py`,
  `exaflow/worker/utils/duck_db_csv_loader.py`,
  `exaflow/worker/exareme3/udf/{udf_service,udf_db}.py`,
  `exaflow/worker/exareme3/lazy_aggregation/lazy_aggregation.py`,
  `exaflow/aggregation_server/server.py`, `exaflow/aggregation_clients/`.

## Worker Startup & DuckDB Reload

Entrypoint: `python -m exaflow.worker.grpc_server [--worker-id ID]` (container
runs `exec` via `bootstrap.sh` so PID 1 receives `SIGTERM`).

1. Starts `grpc.server` (`ThreadPoolExecutor(max_workers=grpc.max_workers)`,
   `grpc_message_options(grpc.max_message_mb)`) and sets gRPC health `"worker"`
   to `NOT_SERVING`.
1. Runs `duck_db_csv_loader.load_all_csvs_from_data_folder("startup")`:
   - Scans `data_path` depth 0 and 1 for dirs containing `CDEsMetadata.json`
     (truthy `code` & `version`) + `>= 1` `*.csv`.
   - Preflights folded model prefixes (`f"{code}:{version}"` with `:`/`-`/`.` ->
     `_`, ASCII-lowercased); collisions raise `DataModelNameCollisionError`
     before opening DuckDB.
   - Transactional rebuild (`DROP TABLE` all existing tables; creates
     `data_models`, `datasets`, `"{prefix}__primary_data"`,
     `"{prefix}_variables_metadata"`). Enforces `binary`/`ordinal` SQL regex &
     range checks and unique `dataset` labels/codes across CSVs.
1. Success -> `"worker"` `SERVING`. Failure -> logs error, stays `NOT_SERVING`,
   **still binds and runs gRPC**.
1. Installs `SIGTERM`/`SIGINT` (`SHUTDOWN_GRACE_SECONDS = 10s`).
   `exaflow/worker/healthcheck.py` checks both gRPC `"worker" == SERVING` and
   DuckDB `SELECT 'HEALTHCHECK'`.

## 12-Stage Worker `RunUdf` Pipeline

Implementation: `exaflow/worker/exareme3/udf/udf_service.py`.

1. **Decode (`grpc_server.py`):** JSON bytes -> `kw_args` and `RunUdfSystemArgs`.
1. **ContextVar logger (`utils/logger.py`):** `@initialise_logger` binds
   `LoggerAdapter` on shared `"exaflow.worker.requests"` (`safe_log_value`).
1. **UDF lookup & lazy wrap:** Fetches from `exareme3_registry`; wraps with
   `lazy_agg(udf)` (`@lru_cache`) when `lazy_aggregation_enabled(key)` is `True`.
1. **Enum restore:** `enforce_enum_order(system_args.metadata)` restores native
   int enumeration keys and declaration order.
1. **DuckDB Arrow query (`udf_db.py`):** Loads `inputdata.variables` +
   (`"dataset"` if `add_dataset_variable`) + union of
   `step_cls.required_input_variables()` using parameterized `WHERE ("dataset"
   IN (?, ...)) [AND (<filter>)]` (`datasets + validation_datasets`) on a
   read-only DuckDB connection -> `pa.Table`.
1. **Agg client:** Creates `Exareme3UDFAggregationClient` iff UDF or any
   preprocessing step requires `ComponentType.AGGREGATION_SERVER`; closed in
   `finally`.
1. **Arrow -> pandas (`pandas_utils.py`):** Converts with `pa.int32 -> Int32`,
   `pa.int64 -> Int64` so missing codes remain `pd.NA`.
1. **Ordered preprocessing loop:** For each step:
   - Enforces `step.check_min_rows` against `privacy.minimum_row_count` (`10`)
     -> `InsufficientDataError`.
   - Projects `[*variables, *step.required_input_variables()]` & slices metadata.
   - Calls `step.transform_data_and_metadata(data=..., metadata=...,
     agg_client=agg_client)` (**raw `agg_client`, never lazy-wrapped**).
   - `RESHAPE`: checks completeness on `[*variables, *output_metadata]`,
     replaces `(data, metadata)`.
   - `PRESERVE`/`FILTER`: verifies index uniqueness/alignment and no output
     column overwrite; checks non-NA completeness on `[*updated_variables,
     *output_names]` (skipped **only** for `missing_values_handler`; NA ->
     `AnalysisExecutionError`); merges only `changed_columns`.
1. **UDF min-rows check:** Enforces `min_rows_check_required(key)` (default
   `True`) -> `InsufficientDataError`.
1. **Invoke UDF:** Always injects `data`; injects `agg_client` (if required & in
   signature) and `metadata` (if in signature).
1. **Encode (`udf_result_serialization.py`):** JSON UTF-8 bytes
   (`result_format="json-bytes-v1"`).
1. **Error translation & unregister:** `InsufficientDataError`, `FedError`
   (translated via `translate_fedloom_error`; message redacted if translated to
   `InsufficientDataError`), `BadUserInput`, and `AnalysisExecutionError` call
   best-effort `agg_client.unregister()` before re-raising (`FAILED_PRECONDITION`,
   `INVALID_ARGUMENT`, `ABORTED`). Other exceptions (incl. `TypeError`) do
   **not** unregister and map to `INTERNAL`.

## Lazy Aggregation

Implementation: `exaflow/worker/exareme3/lazy_aggregation/lazy_aggregation.py`.

Default for `@exareme3_udf(with_aggregation_server=True)`; disable with
`enable_lazy_aggregation=False`.

- **Proxy & cache:** `LazyAggregationClient` queues `copy.deepcopy(values)` on
  `submit` and flushes `_pending` in one `_aggregate_batch` call on first force.
  Rewrites UDF + project functions outside stdlib/site-packages
  (`WeakKeyDictionary` cache), preserving line numbers and discarding unreached
  handles on exception.
- **4 rewrite phases (`_FunctionRewriter`):**
  1. **Extraction:** Lifts pure 1-arg `<recv>.sum|min|max|union(arg)` to
     `_lazy_submit`/`_lazy_force` and eligible project calls to
     `_lazy_defer`/`_lazy_settle`. Skips short-circuit `and`/`or` RHS, ternary
     branches, later `Compare` links, comprehensions, lambdas, `while` tests.
  1. **Scheduling:** Outside `try` and impure `with`, dependency-sorts
     side-effect-free runs: priority `0` submits/defers, `1` pure work, `2`
     forces/settles.
  1. **Interception:** Wraps remaining non-pure project calls in `_lazy_call`;
     skips statically resolved classes/C builtins and `ClassDef`.
  1. **Deferred variant (`_LazyTail`):** For non-async/non-generator helpers
     ending in pure assigns/`return` using only `_lazy_tmp*` handles (and
     tail-bound names), returns `_LazyTail` so consecutive helper calls batch.
- **Author pitfalls:** Lock-step op structure required across workers; closures,
  `self.__priv`, `async def`, lambdas, comprehensions, class `__init__`, and
  preprocessing run eagerly without warning; logging, attribute/subscript
  stores, `try:`, impure `with:`, `return`/`raise`, `numpy.random.*`,
  `inplace=`/`out=`, and loops break batching; referencing any non-tail local in
  a helper `return` disables `_LazyTail`.

## Aggregation Server

Implementation: `exaflow/aggregation_server/server.py`.

- **Keys, ownership & TTL:** State keyed by attempt UUID `context_id`;
  `request_id` verified to match on every RPC (`INVALID_ARGUMENT`).
  `ControllerAggregationClient` sends per-instance UUID in metadata
  `"x-aggregation-owner"` on `Configure` & `Cleanup` (mismatch -> `Status.ERROR`,
  no mutation). Idle contexts evicted after `STALE_CONTEXT_TTL_SECONDS = 86400`
  (24h); tombstones capped at `CANCELLED_CONTEXT_ID_LIMIT = 1024`.
- **RPC transitions:**
  - `Configure(request_id, num_of_workers, context_id)`: active ->
    `ALREADY_CONFIGURED`; tombstoned -> `ERROR`; else creates context -> `OK`.
  - `Aggregate(request_id, step, operations, context_id)`: tombstoned ->
    `ABORTED`; unconfigured -> `INVALID_ARGUMENT`; rejects `step <=
    last_completed_step`, mismatched op types, or mismatched numeric 1st-dim
    lengths. Waits up to `max_wait_for_aggregation_inputs` (`60s` ->
    `DEADLINE_EXCEEDED`). First error is sticky (`agg_ctx.fail`). Deletes step
    once `step.reads >= len(step.inputs[0])`.
    - Numeric (`SUM`/`MIN`/`MAX`, Arrow IPC, kinds `i`/`u`/`f`): `np.result_type`;
      all-int rejects float promotion (`int64`+`uint64` -> `INVALID_ARGUMENT`);
      int `SUM` widens to 64-bit (`int64`/`uint64`).
    - `UNION` (JSON bytes): `sorted(set(concat))` (`dtype=object`); mixed
      incomparable types raise `TypeError` -> `INTERNAL`.
  - `Unregister`: `expected_workers <= 1` -> `MIN_WORKERS`; else decrements and
    completes any waiting steps now meeting threshold.
  - `Cleanup`: verifies `request_id` & `x-aggregation-owner`, pops context,
    records tombstone (even if absent -> `NOT_FOUND`), fails waiting workers
    with `AggregationCancelledError` (`ABORTED`).
- **Clients (`exaflow/aggregation_clients/`):** `BaseAggregationClient` resolves
  DNS once at init via `socket.gethostbyname` (default `172.17.0.1:50051`).
  `ControllerAggregationClient.configure` registers for shutdown cancel;
  `cleanup` never cancels and swallows `RpcError` -> `Status.ERROR`.
  `Exareme3UDFAggregationClient` ravels to 1D and reshapes back iff
  `bool(arr.shape) and agg_np.size == arr.size` (0-D scalars return `(1,)`).
