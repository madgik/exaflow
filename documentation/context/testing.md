# Testing

Testing strategy and validation matrix for Exaflow. For agent rules and focused
test commands, start with `AGENTS.md` at the repository root.

## Frameworks Detected

- Root test framework: pytest.
- Root plugins/dependencies: pytest-xdist, pytest-subtests, pytest-cov.
- Nested validator test framework: pytest.
- CI coverage upload: Qlty coverage action.

## Test Directory Structure

- `tests/standalone_tests`: local tests that should not need a full Exaflow
  environment.
- `tests/standalone_tests/fedloom`: fast parity tests for
  Fedloom algorithms.
- `tests/standalone_tests/fedloom_validation`: shared validation and
  algorithm-boundary validation unit tests; existing parity/prod tests and
  fixtures remain unchanged during validation migrations.
- `tests/algorithm_validation_tests`: environment-backed algorithm validation
  tests using local services from `inv deploy`.
- `tests/prod_env_tests`: production-like tests using Docker, kind, Helm, and
  Exaflow service pods.
- `tests/prod_env_tests/expected`: expected algorithm result fixtures.
- `tests/test_data`: CSV and CDE metadata fixtures.
- `tests/testcase_generators`: helpers for generating expected cases; excluded
  from pytest recursion in `pyproject.toml`.
- `exadata-validator/tests`: tests for the nested validator package.

## Fast Tests

Use focused standalone tests while developing:

```bash
uv run pytest -q tests/standalone_tests
```

Library-only checks, simulated aggregation helpers, and diagnostic/import
conventions are maintained in the [library guide](../../exaflow/algorithms/fedloom/AGENTS.md#focused-checks).

Application checks require complete translation coverage for consumed library
reasons and cover worker logging, cleanup, controller boundaries, HTTP 462,
RabbitMQ replies, and a real worker gRPC error round trip.

Both algorithm validator tiers run the exception-convention and translation test
modules once per invocation with selected algorithms. The separate
`fedloom_error_contract` result must pass before integration can report
`"done": true`. Failure output includes the pytest diagnostics and rerun command.
See [application error translation](conventions.md#application-error-translation).

```bash
uv run pytest -q tests/standalone_tests/controller/test_worker_rpc_errors.py
```

```bash
uv run pytest -q tests/standalone_tests/exareme3/test_error_translation.py tests/standalone_tests/exareme3/test_udf_service.py tests/standalone_tests/controller/services/test_exareme3_strategy_execution.py
```

## Algorithm Integration Tooling

Runtime wrapper tests follow domain folders under
`tests/standalone_tests/exareme3`; Fedloom tests retain their family
folders. Test recursive discovery and import idempotence when moving wrappers
or preprocessing steps. Scaffold and validator tools resolve nested wrappers and
reject duplicate filenames; runtime domain and Fedloom family may differ.

```bash
uv run pytest -q tests/standalone_tests/test_algorithm_integration_driver.py tests/standalone_tests/test_import_algorithm_modules_idempotent.py
```

Integration and fast validation run focused tests without Ruff or formatters;
formatting and import-order checks belong to commit hooks and CI.

Fedloom domain tests follow `outliers`, `feature_engineering`, and `compose`.
Mixed-effects tests remain in `mixed_effects`, exercising the renamed
`mixed_effects_utils.py` through their model imports. During an uncommitted
package move, the algorithm validator can flag a deliberately deleted package
initializer as a missing touched registration file. Check the replacement
package exports and imports directly; do not restore the obsolete package just
to satisfy that check.

The existing-algorithm validator still enforces canonical artifact names. Known
gaps as of the domain refactor: K-means has input-based prod tests without a
`kmeans_expected.json` fixture; regression CV prod tests use
`test_linearregression_cv.py` and `test_logisticregression_cv.py`; logistic CV
standalone coverage lives in `test_classification_cv.py`. These produce four
artifact-layout failures when validating K-means and both regression CV IDs,
despite passing focused tests and runtime import/specification checks. This
refactor does not rename those core tests or manufacture expected fixtures.

## Full Local Standalone Tests

CI runs:

```bash
uv run pytest -q -n auto --dist worksteal --cov=exaflow --cov-report=xml:standalone_cov.xml tests/standalone_tests
```

## Environment-Backed Tests

Algorithm validation tests require local service deployment:

```bash
uv run inv create-configs
uv run inv deploy --no-install-dep
uv run pytest tests/algorithm_validation_tests/exareme3 --verbosity=4
```

Prod environment tests require Docker, kind, Helm, Kubernetes resources, built
images, generated worker data paths and a private `RABBITMQ_TEST_URL`.

```bash
uv run pytest tests/prod_env_tests --verbosity=4
```

Do not claim these suites passed unless the environment was actually running and
the command completed successfully.

## Nested Validator Tests

Run from the nested package:

```bash
cd exadata-validator
uv run pytest -q
```

CI also builds the package and smoke-tests the wheel.

## Fixtures and Mocks

- Data-model fixtures live under `tests/test_data`.
- Prod expected result fixtures live under `tests/prod_env_tests/expected`.
- Algorithm validation expected fixtures live under
  `tests/algorithm_validation_tests/exareme3/expected`.
- Worker data path generation is handled by `tests/worker_data_paths_builder.py`.
- Library helper usage is described in the [local guide](../../exaflow/algorithms/fedloom/AGENTS.md#focused-checks).

## Critical Paths That Need Strong Coverage

- Algorithm request validation and specification DTO compatibility.
- Dynamic algorithm discovery and UDF registration.
- Worker data loading, preprocessing, and minimum-row privacy checks.
- Aggregation server configure/aggregate/cleanup lifecycle.
- gRPC protobuf compatibility between controller, workers, and aggregation
  server.
- Deployment templates that affect service discovery, config, volumes, or image
  tags.
- `exadata-validator` CSV/CDE validation behavior and CLI reporting.

## Validation Matrix

| Change type | Required validation |
| --- | --- |
| Docs-only change | `git diff --check`; inspect rendered paths/links where practical. |
| Algorithm core change | Follow the [library checks](../../exaflow/algorithms/fedloom/AGENTS.md#focused-checks); run application integration checks when integration changes. |
| Algorithm wrapper/spec change | Focused standalone tests plus spec/request validation tests or algorithm validation skill. |
| API behavior change | Controller standalone API tests and relevant prod/algorithm validation tests if runtime behavior changes. |
| Worker data/UDF change | Focused worker/UDF standalone tests; environment-backed tests if gRPC/runtime behavior changes. |
| Aggregation change | `tests/standalone_tests/aggregation_server`; focused algorithm tests that use aggregation server. |
| Config/deployment change | `helm template kubernetes/`; relevant Invoke dry/manual checks; prod environment tests when feasible. |
| Protobuf change | Regenerate generated files; run gRPC/aggregation/controller tests. |
| Privacy change | Focused tests plus human review; run environment-backed tests if behavior changes. |
| Dependency update | Lockfile update, focused tests, lint/format, and CI-equivalent suite where feasible. |
| Refactor without behavior change | Focused tests for touched modules and broader standalone tests if shared code moved. |
| `exadata-validator` change | `cd exadata-validator && uv run pytest -q`; build/smoke test if packaging or CLI changes. |

## RabbitMQ transport

Focused fake-AMQP tests live in `tests/standalone_tests/controller/rabbitmq`.
Controller concurrency and Uvicorn shutdown tests cover exclusive intake, prefetch and queue
cancellation; aggregation gRPC tests cover independent execution contexts.
Algorithm validation stays on HTTP and requires no broker.

RabbitMQ configuration tests cover disabled-feature validation, independent
publication deadlines, and ten seconds of headroom in the controller's lifespan
shutdown budget. Helm rendering checks decimal integer environment values and
fractional timeout values; it requires Helm on `PATH`.

Consumer regressions cover missing destinations before execution, unroutable
replies, broker nacks, transient publish retries, publisher-connection isolation
and reconnect, failed settlement, completed result retention and eviction, and
concurrent reply-channel cleanup. Shutdown closes the consumer and publisher
connections concurrently inside one operation timeout. Real broker
tests also exercise deleted destinations and a full reply queue while another
analysis succeeds. Shared logging tests check bounded logger/handler counts and
concurrent request context isolation in the controller and worker.

Shared DTO and intake tests enforce `^[A-Za-z0-9_-]{1,128}$` for caller-provided
analysis request IDs. HTTP rejects invalid body IDs with 422 before orchestration;
AMQP validates its correlation property before assigning it to the DTO or
consulting execution/result caches. Cover lengths 1/128/129, control characters,
spaces, punctuation, Unicode, nullable/omitted body IDs, and body/header conflicts.

Run controller/logging regressions without supplying `LOG_LEVEL` or
`FRAMEWORK_LOG_LEVEL`: the config loader defaults missing/empty values to `INFO`.
The full-reply-queue production regression checks the source queue's `x-death`
queue, reason, and count; a dead-letter delivery's `x-delivery-count` is not a
reliable measure of analysis executions.

The production workflow passes `tests/prod_env_tests/deployment_configs/kubernetes_values.yaml`
as a Helm override for both rendering and installation. This keeps chart defaults
for omitted settings such as the Flower ports. CI overrides the image repository
with the local kind registry. Before installation it creates one-day Flower test
credentials and one Flower TLS Secret. Never use these credentials for production.

Production tests provision `tests/prod_env_tests/deployment_configs/rabbitmq.yaml`
in kind, pinned to RabbitMQ 4.4.1 with a 2Gi memory limit. `RABBITMQ_TEST_URL`
is required. All analyses use `tests/prod_env_tests/analysis_client.py`.
HTTP remains available for health, metadata and landscape operations.
CI runs one serial suite on one deployment. Only set `RABBITMQ_TEST_RECOVERY=1`
on a dedicated test cluster. The recovery test restarts the broker and replaces
the controller, then waits for readiness before returning. Broker access uses kind
host port 5679 mapped to NodePort 30001 instead of a restart-sensitive port-forward.
Production and local algorithm validation share the payload builder, including required
missing-value preprocessing. See `documentation/rabbitmq-analysis.md`.

## Flower

Keep the two Python environments independent. The Python 3.12 coordinator,
CLI, app, reader and numerical reference tests belong in `exaflow-flower/tests/`.
Root tests cover Python 3.11 discovery, strategy, routing, worker export,
Helm and cross-project behavior. From the repository root run

```bash
(cd exaflow-flower && uv sync --locked && uv run --locked python -m pytest -q tests)
uv run --locked pytest -q tests/standalone_tests/controller/services/flower tests/standalone_tests/controller/rabbitmq tests/standalone_tests/test_worker_prepare_flower.py tests/standalone_tests/test_flower_deployment.py
FLOWER_LOCAL_TEST=1 uv run --locked python -m pytest -q tests/flower_integration_tests
```

The Flower suite needs Bash, OpenSSL and loopback ports for the two-worker TLS test.
The optional local test needs loopback ports and both synced environments.
It generates service configurations and starts and stops the local cluster
through the Invoke tasks using a temporary copy of the Flower project. The test installs the distributed mean fixture alongside
XGBoost in that copy, runs both algorithms on the same cluster and checks
the mean against DuckDB. The production bundle includes only installed apps.
Real DuckDB data, worker preparation, coordinator and Flower apps exercise the file
and HTTP contracts.
Worker discovery and RPC delivery run in process. The existing RabbitMQ kind
suite covers the full deployment in `tests/prod_env_tests/test_xgboost.py`.
Both tests use the same EDSD reference fixture.

### Release verification

Run the following checks on a disposable deployment with synthetic data or test
fixtures. Record the candidate revision and image tags with the results.

- Set `flower.max_concurrent_runs=1`. Submit two Flower analyses and a native
  analysis. Check that the second Flower request waits and native work can
  finish while the first Flower request is running.
- Exercise controller and coordinator restarts separately. Check that startup
  drains outstanding runs before admitting new work. A lost attempt must never
  supply a result to a later attempt. Check `/healthcheck/rabbitmq` for recovery.
- Verify a worker with an unready SuperNode disappears from discovery on refresh
  and returns after both containers recover. After a failed analysis, check
  that an idle worker removes expired files on the next sweep.
- Disable Flower and verify that XGBoost disappears from the specifications
  while native discovery and execution continue to work.
