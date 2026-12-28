# Testing Strategy, Guard Tests & Validation Matrix

- **Scope:** Test suites, prerequisites, Helm skip behavior, contract guard
  tests, fixtures, change-type validation matrix, and algorithm skill gates.
- **Key files:** `tests/README.md`, `tests/standalone_tests/`,
  `tests/algorithm_validation_tests/`, `tests/prod_env_tests/`,
  `tests/worker_data_paths_builder.py`, `exadata-validator/tests/`.

## Test Suites & Prerequisites

| Suite | Path | Prerequisites | Preferred Agent Command |
| --- | --- | --- | --- |
| Focused standalone | `tests/standalone_tests/<path>` | `uv` only (Helm optional; see below) | `uv run pytest -q tests/standalone_tests/<path>` |
| Full standalone | `tests/standalone_tests` | `uv` only | `uv run pytest -q tests/standalone_tests` |
| Fedloom library | `tests/standalone_tests/fedloom`, `fedloom_validation` | `uv` only | `uv run pytest -q tests/standalone_tests/fedloom/<family>/test_<alg>.py` |
| Nested validator | `exadata-validator/tests` | Nested `uv` env | `cd exadata-validator && uv run pytest -q` |
| Algorithm validation | `tests/algorithm_validation_tests/exareme3` | Local services via `inv` (below) | `uv run pytest -q tests/algorithm_validation_tests/exareme3/<file>` |
| Prod environment | `tests/prod_env_tests` | Docker + kind + Helm + RabbitMQ + `.data_paths` | `uv run pytest -q tests/prod_env_tests/test_<alg>.py` |

- **Algorithm validation prerequisites** (required before running
  `tests/algorithm_validation_tests/exareme3`):

```bash
uv run inv create-configs
uv run inv deploy --no-install-dep
uv run pytest -q tests/algorithm_validation_tests/exareme3/<file>
```

- **Helm-dependent standalone skips:** Tests that shell out to `helm template`
  skip automatically via `@pytest.mark.skipif(shutil.which("helm") is None,
  reason="helm is not installed")` when `helm` is absent from `PATH`:
  - `tests/standalone_tests/controller/test_controller_probes.py` (5 Helm tests)
  - `tests/standalone_tests/test_worker_probes.py`
  - `tests/standalone_tests/controller/rabbitmq/test_settings.py::test_helm_rabbitmq_values_keep_decimal_integers_and_fractional_timeouts`
  When validating Helm changes, confirm `helm` is installed so these run rather
  than silently skipping.
- Markers (`pyproject.toml`): `slow`, `very_slow`. `tests/testcase_generators/`
  is excluded via `norecursedirs`. Never report environment-backed suites as
  passing unless backing services actually ran.

## Contract and Guard Tests

| Guard Test Path (`tests/standalone_tests/...`) | Contract Enforced |
| --- | --- |
| `test_fedloom_import_boundary.py` | AST scan: `fedloom` never imports `exaflow` outside `exaflow.algorithms.fedloom` |
| `test_fedloom_exception_convention.py` | AST scan: every non-bare `raise` in `fedloom` calls a `FedError` subclass with `reason` |
| `exareme3/test_error_translation.py` | Every `FedErrorReason` has an explicit policy in `_TRANSLATIONS` |
| `exareme3/test_udf_service.py` | Worker UDF pipeline, preprocessing projection/min-rows/completeness, error translation |
| `controller/test_worker_rpc_errors.py` | Real worker gRPC round-trip (`INVALID_ARGUMENT`/`FAILED_PRECONDITION`/`ABORTED`/`INTERNAL`) |
| `controller/services/test_analysis_service.py` | Shared HTTP/AMQP admission (`analysis_slot`) and validation-vs-slot ordering |
| `controller/services/api/test_validate_algorithm_request.py` | `AnalysisRequestDTO`, 7-stage semantic validation, strict `StatType` & parameter checks |
| `controller/services/test_cde_level_order.py` | `binary`/`ordinal` declared level order equality & WLA compatibility |
| `controller/services/test_exareme3_strategy_execution.py` | Off-event-loop execution, controller `FedError` translation, dataset-label audit logging |
| `controller/services/test_exareme3_aggregation_strategy.py` | Aggregation `Configure`/`Cleanup`, gRPC deadlines, failed-configure short cleanup |
| `controller/services/test_aggregation_cleanup_on_cancel.py` | Disconnect/cancel cleanup ordering (waits for thread), refused `Configure` safety |
| `controller/services/test_udf_fanout.py` | Handler-order preservation, worker skipping, all-insufficient error, sibling cancel, empty handlers `[]` |
| `test_inputdata_utils_integer_codes.py` | Integer dataset code selection from CSV via `fetch_data` |
| `lazy_aggregation/` | AST rewrite patterns + eager/lazy parity & `MAX_LAZY_ROUNDS` across all aggregation algorithms |
| `aggregation_server/` | Real gRPC `Configure`/`Aggregate`/`Unregister`/`Cleanup`, ownership tokens, tombstones, TTL |
| `test_preprocessing_output_specifications.py`, `test_dynamic_preprocessing_output_specifications.py` | Static & dynamic `outputs` resolution, DTO serialization, proto round-trip, `NominalColumnCreator` |
| `test_algorithm_discovery_location.py`, `test_import_algorithm_modules_idempotent.py` | Cwd-independent recursive discovery & non-package import idempotence |
| `test_algorithm_integration_driver.py` | Scaffold, validator, layout resolution, duplicate wrapper rejection, placeholder checks |
| `test_duck_db_csv_loader_types.py`, `test_duck_db_csv_loader_dataset_variables.py`, `test_worker_info_db.py`, `test_udf_db_filters.py` | Integer CDE loading, dataset labels/variables, worker info queries, SQL filter binding |
| `test_worker_grpc_message_size.py` | `GRPC_MAX_MESSAGE_MB` propagation & `WorkerMessageTooLargeError` across all 3 services |
| `controller/test_controller_probes.py`, `test_worker_probes.py`, `test_worker_image.py`, `test_worker_sigterm.py` | Helm probes, `220s` grace math, `GRPC_MAX_WORKERS=36`, PID-1 `SIGTERM` *(Helm tests skip if no `helm`)* |
| `controller/services/test_shutdown_budget.py`, `test_kill_controller.py` | RPC cancellation, bounded WLA/pool join, `tasks.py` `195s` parity & no-`exaflow`-import rule |
| `controller/rabbitmq/` | Fake-AMQP dual connections, `ReplyCache`, `RequestID` regex, shutdown headroom, Helm decimal ints |
| `test_request_logging.py` | Bounded shared loggers & concurrent `ContextVar` isolation (run without `LOG_LEVEL` for `INFO` default) |

## Test Data & Fixtures

- **Data models (`tests/test_data/`):** `dementia_v_0_1`,
  `longitudinal_dementia_v_0_1`, `tbi_v_0_1`.
- **Worker fixture builder:**
  `uv run python tests/worker_data_paths_builder.py --workers localworker1 localworker2`
  assigns `*0.csv` (excluding `*10.csv`) and `*test.csv` to the first listed
  worker, round-robins remaining non-test CSVs across other workers, and writes
  `tests/test_data/.data_paths/<worker_id>/<model>/`.
- **Expected JSONs:** `tests/prod_env_tests/expected/<alg>_expected.json` and
  `tests/algorithm_validation_tests/exareme3/expected/`. Update only for
  justified behavior changes.
- **Standalone fixtures (`tests/standalone_tests/conftest.py`):** Autouse
  `_reset_controller_shutdown()`; `configured_output_signing_key` provides a
  test `SecretBytes` key.
- **RabbitMQ prod tests:** `tests/prod_env_tests/deployment_configs/rabbitmq.yaml`
  (`rabbitmq:4.4.1`, `2Gi`, kind port `5679 -> NodePort 30001`).
  `RABBITMQ_TEST_URL` enables broker cases; `RABBITMQ_TEST_RECOVERY=1` is
  CI-only for restarting the dedicated kind test broker/controller (never target
  shared clusters). Check source-queue `x-death` rather than `x-delivery-count`.

## Change-Type Validation Matrix

| Change Type | Required Focused Checks |
| --- | --- |
| Docs / LLM wiki | `git diff --check`; verify all relative paths and heading anchors |
| Fedloom math / validation | `fedloom/<family>/test_<alg>.py`, `fedloom_validation`, `test_fedloom_import_boundary.py`, `test_fedloom_exception_convention.py` |
| Exareme3 wrapper / spec / preprocessing | `exareme3/...`, `test_error_translation.py`, `test_udf_service.py`, `test_preprocessing_output_specifications.py`, `validate_algorithms.py` |
| New algorithm end-to-end | `integrate_new_algorithm.py --skip-scaffold` until `"done": true` (zero `failed`/`warnings`, incl. `fedloom_error_contract`); add `--strict` if prod env up |
| Controller API / validation / WLA | `controller/services/test_analysis_service.py`, `controller/services/api/test_validate_algorithm_request.py`, `controller/services/test_cde_level_order.py`, `controller/test_worker_rpc_errors.py` |
| Controller strategy / fan-out / agg | `controller/services/test_exareme3_strategy_execution.py`, `test_exareme3_aggregation_strategy.py`, `test_aggregation_cleanup_on_cancel.py`, `test_udf_fanout.py` |
| RabbitMQ transport | `controller/rabbitmq/`, `controller/services/test_shutdown_budget.py`, `test_request_logging.py` |
| Worker / DuckDB / UDF / lazy agg | `test_duck_db_csv_loader_*.py`, `test_udf_db_filters.py`, `test_inputdata_utils_integer_codes.py`, `exareme3/test_udf_service.py`, `lazy_aggregation/`, `test_worker_*.py` |
| Aggregation server / clients | `aggregation_server/`, `controller/services/test_exareme3_aggregation_strategy.py`, `lazy_aggregation/test_lazy_aggregation_algorithms.py` |
| Protobuf schema | Regenerate with `protoc`; run `aggregation_server/`, `controller/test_worker_rpc_errors.py`, `test_worker_run_udf_response.py` |
| Helm / Docker / `tasks.py` | `test_controller_probes.py`, `test_worker_probes.py`, `test_worker_image.py`, `test_kill_controller.py`, `controller/rabbitmq/test_settings.py`, scoped `helm template --show-only` |
| `exadata-validator` | `cd exadata-validator && uv run pytest -q` (+ `uv build` & wheel smoke test if CLI/packaging changed) |

## Algorithm Skill Gates

```bash
uv run python .agents/skills/exaflow-algorithm-scaffold/scripts/integrate_new_algorithm.py \
  --repo-root . --algorithm <algorithm_id> --family <family>            # re-run with --skip-scaffold
uv run python .agents/skills/exaflow-algorithm-validate/scripts/validate_algorithms.py --repo-root .
uv run python .agents/skills/exaflow-algorithm-validate/scripts/validate_algorithms.py --repo-root . --new-algorithm <algorithm_id>
```

Both tiers run `fedloom_error_contract` once per invocation and skip Ruff.
During uncommitted package moves, `validate_algorithms.py` may flag a deleted
`__init__.py`; verify replacement exports rather than restoring it.
