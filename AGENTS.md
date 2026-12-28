# Exaflow Agent Instructions

Canonical entrypoint for AI coding agents and reviewers: non-negotiable rules,
section-level task routing, and essential commands. Deep reference lives in
[`documentation/context/`](documentation/context/README.md).

## What Exaflow Is

Exaflow is the federated statistical execution engine behind MIP: a Python
`3.11` FastAPI/Uvicorn **controller** validates requests, discovers **gRPC
workers** holding **DuckDB** datasets loaded from CSVs, dispatches **Exareme3**
UDFs backed by **Fedloom**, and coordinates vector reductions via an optional
**aggregation server** (plus RabbitMQ AMQP transport, required in Helm).
`exadata-validator/` is a nested offline CLI package.

## Wiki Task Router

**Retrieval rule:** Open only the routed `#section` or file. Stop reading once
your question is answered; open a conditional link only when its trigger
matches.

| Task | Start Here | Only If... |
| --- | --- | --- |
| Flow, UDF fan-out, concurrency, pools | [Flow & fan-out](documentation/context/architecture.md#request-lifecycle-and-udf-fan-out-semantics), [Concurrency](documentation/context/architecture.md#concurrency-model-and-cross-service-thread-sizing) | Controller/WLA trap: [gotchas](documentation/context/gotchas-and-invariants.md#controller-wla-and-transports) |
| Controller shutdown, probes, timeouts | [Probes & shutdown](documentation/context/architecture.md#kubernetes-probes-and-shutdown-budget) | Helm/Invoke parity: [guard tests](documentation/context/testing-and-validation.md#contract-and-guard-tests) |
| Finding files, symbols, focused tests | [repo-map.md](documentation/context/repo-map.md) | Algorithm/step lookup: [catalog](documentation/context/algorithms-catalog.md) |
| CDE `StatType`, int coding, DuckDB, WLA, filters | [data-types-and-filters.md](documentation/context/data-types-and-filters.md) | Offline CLI: [exadata-validator](exadata-validator/AGENTS.md) |
| FastAPI routes, DTOs, status codes, validation | [Endpoints](documentation/context/api-and-transports.md#fastapi-http-endpoints), [Validation](documentation/context/api-and-transports.md#analysisrequestdto-and-7-stage-validation-pipeline), [Status](documentation/context/api-and-transports.md#http-error-and-status-mapping) | AMQP: [RabbitMQ](documentation/context/api-and-transports.md#rabbitmq-amqp-analysis-transport) |
| RabbitMQ consumer, `ReplyCache`, health | [RabbitMQ](documentation/context/api-and-transports.md#rabbitmq-amqp-analysis-transport) | Helm secrets: [Helm](documentation/context/config-and-deployment.md#kubernetes-and-helm-chart) |
| Protobuf schemas & stub regeneration | [gRPC & protos](documentation/context/api-and-transports.md#grpc-and-protobuf-contracts) | Wire notes: [protos/README](exaflow/protos/README.md) |
| Worker `RunUdf`, DuckDB, lazy agg, Agg Server | [RunUdf](documentation/context/worker-and-aggregation.md#12-stage-worker-runudf-pipeline), [Lazy](documentation/context/worker-and-aggregation.md#lazy-aggregation), [Agg](documentation/context/worker-and-aggregation.md#aggregation-server) | Trap: [Worker](documentation/context/gotchas-and-invariants.md#worker-and-duckdb) / [Agg](documentation/context/gotchas-and-invariants.md#aggregation-server-and-lazy-aggregation) |
| Looking up algorithms, steps, Fedloom symbols | [algorithms-catalog.md](documentation/context/algorithms-catalog.md) | Math docs: [fedloom/README](exaflow/algorithms/fedloom/README.md) |
| Authoring Exareme3 algorithms, specs, error policies | [algorithms-contracts.md](documentation/context/algorithms-contracts.md) | Policy table: [errors](documentation/context/algorithms-contracts.md#application-error-translation) |
| Authoring `PreprocessingStep`s & `outputs` | [Preprocessing contract](documentation/context/algorithms-contracts.md#preprocessingstep-contract-and-declared-outputs) | Domain table: [exareme3/README](exaflow/algorithms/exareme3/README.md#domain-layout) |
| Pure library work inside Fedloom | [fedloom/AGENTS.md](exaflow/algorithms/fedloom/AGENTS.md) | Export omissions: [inventory](documentation/context/algorithms-catalog.md#fedloom-library-inventory) |
| Adding a new federated algorithm | [Scaffold skill](.agents/skills/exaflow-algorithm-scaffold/SKILL.md) | Error policies: [errors](documentation/context/algorithms-contracts.md#application-error-translation) |
| Validating an existing/modified algorithm | [Validate skill](.agents/skills/exaflow-algorithm-validate/SKILL.md) | Legacy gaps: [exceptions](documentation/context/algorithms-catalog.md#known-existing-algorithm-validator-layout-exceptions) |
| Configs, env vars, `OUTPUT_SIGNING_KEY`, `tasks.py`, Helm, CI | [config-and-deployment.md](documentation/context/config-and-deployment.md) | Chart templates: [kubernetes/AGENTS](kubernetes/AGENTS.md) |
| Tests, guard tests, Helm skips, validation matrix | [Validation matrix](documentation/context/testing-and-validation.md#change-type-validation-matrix) | Library checks: [fedloom](exaflow/algorithms/fedloom/AGENTS.md#focused-checks) |
| Privacy gates, signing risk, rollout, debugging traps | [security-privacy-and-risks.md](documentation/context/security-privacy-and-risks.md) | Known quirks: [gotchas](documentation/context/gotchas-and-invariants.md) |

## Non-Negotiable Rules

### Architecture Boundaries

- **Controller HTTP** (`exaflow/controller/http/`): route parsing & HTTP error
  mapping only; DTOs/validation in `services/api/`; orchestration in `services/`.
- **Worker** (`exaflow/worker/`): DuckDB loading, preprocessing, UDF execution,
  lazy aggregation, and worker-side privacy checks.
- **Exareme3 vs Fedloom**: wrappers, specs, and `@exareme3_udf` live in domain
  folders under `exaflow/algorithms/exareme3/` (never create a generic
  `preprocessing/` folder; keep CV/steps beside their domain). Math cores live
  in `exaflow/algorithms/fedloom/` and **must never** import `exaflow` outside
  `exaflow.algorithms.fedloom` (`test_fedloom_import_boundary.py`).
- **Error ownership**: Fedloom raises `FedError` + explicit `FedErrorReason`
  (`test_fedloom_exception_convention.py`); Exareme3 translates every consumed
  reason in `exaflow/algorithms/exareme3/utils/error_translation.py`
  (`test_error_translation.py`). See
  [application error translation](documentation/context/algorithms-contracts.md#application-error-translation).
- **No backwards compatibility by default**: do not add legacy shapes, aliases,
  fallbacks, deprecated fields, or shims unless requested. Document breaking
  changes instead.
- **Configuration**: read config through component modules
  (`exaflow/{controller,worker,aggregation_server}/__init__.py`), not ad-hoc
  `os.getenv`.
- **Protobufs & nested package**: regenerate `.proto` stubs via `protoc`
  (never hand-edit); keep `exadata-validator/` deps/lockfile separate.

### Coding, Lint & Output Discipline

- Python `>=3.11,<3.12` via `uv`; 88-char lines, double quotes, single-line
  imports; no static typechecker configured.
- **Never run Ruff, formatters, or import sorters manually** — pre-commit and
  `lint.yml` own mechanical formatting. If a hook reformats Markdown, stage and
  retry.
- **Avoid high-output commands** unless requested/needed: no unscoped `find .`,
  `tree`, `ls -R`, `rg --files`, `pytest -s`/`-vv`, coverage, prod-env suites,
  `docker logs`, `kubectl logs`/`describe`, unscoped `helm template`, or
  unscoped `git diff`/`git log -p`. Use `-q`, `--stat`, `--show-only`, focused
  paths.
- Never leave `TODO`, `NotImplementedError`, or `__REPLACE_ME_*__` in completed
  algorithm work.

### Security & Privacy Rules

- Never commit or log secrets, RabbitMQ URLs, `OUTPUT_SIGNING_KEY`, or raw
  local dataset values.
- Never lower privacy thresholds, disable checks, bypass aggregation cleanup,
  or run destructive commands (`inv cleanup`, cluster deletes) without explicit
  confirmation.
- Human review required: privacy thresholds/checks, output signing, breaking
  API/proto/Helm changes, dependency updates, CI publish paths.

#### Preprocessing minimum-row checks

- Override `PreprocessingStep.check_min_rows` to `True` when fitting shared
  parameters across workers (pooled scalers, PCA, K-means fitting); checked
  after earlier drops and before aggregation.
- Leave `check_min_rows = False` for local transforms (drops, local imputation,
  winsorization, fixed rules, K-means replay) unless an explicit privacy policy
  requires a worker minimum.
- `@exareme3_udf(check_min_rows=...)` (default `True`) checks immediately before
  UDF execution. Worker checks count all worker rows; per-dataset masking is
  separate.

#### Preprocessing output completeness

- Every `PreprocessingStep` except `missing_values_handler` must emit non-NA
  values in every created (`outputs`) or replaced (`updated_variables`) column
  (`[*variables, *output_metadata]` for `RESHAPE`); any NA raises
  `AnalysisExecutionError`.

## Essential Commands

```bash
uv sync --all-groups
uv run pytest -q tests/standalone_tests/<path>
uv run pytest -q tests/standalone_tests/test_fedloom_import_boundary.py \
  tests/standalone_tests/test_fedloom_exception_convention.py \
  tests/standalone_tests/exareme3/test_error_translation.py
./run_analysis -a pca -y leftamygdala lefthippocampus -d PPMI_0 -m dementia:0.1
uv run python .agents/skills/exaflow-algorithm-scaffold/scripts/integrate_new_algorithm.py \
  --repo-root . --algorithm <algorithm_id> --family <family>   # re-run with --skip-scaffold
uv run python .agents/skills/exaflow-algorithm-validate/scripts/validate_algorithms.py \
  --repo-root . --new-algorithm <algorithm_id>
```

## Definition of Done & PR Report

- Minimal diff; no unrelated formatting churn; update affected
  `documentation/context/` pages when contracts/commands/architecture/risks
  change.
- Focused tests passed; name unrun checks with reason and residual risk.
- Report: summary, files changed, validation run, compatibility/risk impact
  (API, specs, protos, privacy, Helm), rollback notes for runtime/deploy changes.
