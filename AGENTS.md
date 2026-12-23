# Agent Instructions

This file is the canonical repository guidance for AI coding agents and human
reviewers. Read it before changing code, tests, documentation, deployment
manifests, or agent skills.

Durable reference material lives under `documentation/context/` — start with
`documentation/context/README.md` for the file index. Use this file for
non-negotiable rules, algorithm workflow, and scope; use the context directory
for full command lists, architecture detail, and validation matrices.

For library-only work, follow the [Fedloom development guide](exaflow/algorithms/fedloom/AGENTS.md).
The application integration workflow below applies when application integration
is requested.

## Project Overview

Exaflow is the execution engine behind the Medical Informatics Platform. It
orchestrates federated classical algorithms across multiple workers that hold
DuckDB-backed datasets. The main runtime is a Python 3.11 backend/service system
with a FastAPI/Uvicorn controller, gRPC workers, optional aggregation server,
algorithm implementations, Kubernetes deployment manifests, and a nested
`exadata-validator` Python package.

Keep the native Exareme3 pipeline and optional Flower runtime independent.
The Python 3.12 project in `exaflow-flower/` owns its coordinator, Flower
apps, prepared-data reader, XGBoost dependencies and tests under
`exaflow-flower/tests/`. The Python 3.11 root owns request validation, routing,
worker export, deployment and all integration tests under `tests/`. Never import
across environments. Use the JSON specification, HTTP/JSON and worker-local
Arrow IPC files with a JSON manifest. See [testing](documentation/context/testing.md#flower)
and [risks](documentation/context/risk-register.md).

## Repository Layout

| Path | Purpose |
| --- | --- |
| `exaflow/controller/http` | HTTP API endpoints; FastAPI routes in `endpoints.py`, served by Uvicorn. |
| `exaflow/controller/services` | Controller-side validation, worker landscape aggregation, execution strategies, and task handlers. |
| `exaflow/worker` | Worker gRPC service, DuckDB loading, UDF execution, and worker metadata services. |
| `exaflow/aggregation_server` | Optional gRPC aggregation service for federated vector operations. |
| `exaflow/algorithms/exareme3` | Runtime algorithm wrappers, preprocessing steps, specifications, and UDF registrations. |
| `exaflow/algorithms/fedloom` | Fedloom statistical implementations and method documentation. |
| `exaflow/protos` | gRPC protobuf definitions and generated Python files. |
| `tests/standalone_tests` | Fast local tests for core logic, services, UDFs, aggregation, and algorithms. |
| `tests/algorithm_validation_tests` | Environment-backed algorithm validation suites. |
| `tests/prod_env_tests` | Production-like Kubernetes/kind validation tests and expected fixtures. |
| `tests/test_data` | Data-model fixtures and CSV datasets used by runtime and tests. |
| `documentation` | Human-facing API, algorithm, user-story, setup, and context docs. |
| `documentation/context` | Durable repository context for future agents and reviewers. |
| `kubernetes` | Helm chart, values, templates, and deployment docs. |
| `exadata-validator` | Separate Python package that validates data-model folders using DuckDB. |
| `.agents/skills` | Canonical Exaflow algorithm scaffold and validation skills. |
| `.github/workflows` | CI for lint, standalone tests, algorithm validation, prod tests, image publishing, and validator packaging. |
| `tasks.py` | Invoke tasks for config generation, local deployment, service lifecycle, data loading, and cleanup. |
| `run_analysis` | CLI helper that builds and posts analysis execution requests. |

## Stack

- Language/runtime: Python `>=3.11,<3.12`.
- Package manager: uv; root lockfile is `uv.lock`.
- Controller: FastAPI and Uvicorn.
- Worker/API transport: gRPC, protobuf, grpcio health checks.
- Local persistence: DuckDB loaded from CSV datasets.
- Data/science stack: NumPy, SciPy, pandas, scikit-learn, statsmodels, pyarrow.
- Config: TOML templates read through `envtoml` or `tomli`, with selected values
  interpolated from environment variables.
- Deployment: Dockerfiles for controller, worker, aggregation server; Helm chart
  under `kubernetes`; kind is used by prod environment tests.
- Testing: pytest, pytest-xdist, pytest-subtests, pytest-cov.
- Lint/format: CI and pre-commit include Ruff, whitespace, JSON,
  debug-statement, and mdformat hooks. Agents must not run Ruff manually.
- Nested package: `exadata-validator` has its own `pyproject.toml`,
  `uv.lock`, tests, and package build workflow.

## Essential Commands

Root package setup and local deployment:

```bash
uv sync --all-groups
cp .deployment.sample.toml .deployment.toml   # first time only
uv run inv create-configs
uv run inv deploy
```

Focused tests while developing (preferred for agents):

```bash
uv run pytest -q tests/standalone_tests
```

Run an analysis through the helper CLI:

```bash
./run_analysis -a pca -y leftamygdala lefthippocampus -d PPMI_0 -m dementia:0.1
```

Full install, build, test, deployment, and Kubernetes command lists live in
`documentation/context/commands.md`. Test strategy, CI equivalents, and the
validation matrix live in `documentation/context/testing.md`.

CI runs the full standalone suite with coverage (reference only — agents should
use the focused `-q` commands above unless explicitly asked to reproduce CI):

```bash
uv run pytest -q -n auto --dist worksteal --cov=exaflow --cov-report=xml:standalone_cov.xml tests/standalone_tests
```

## Lint / Format / Typecheck

CI and commit hooks run formatting and import-order checks. Agents must not run
Ruff manually; it is noisy for this workflow and should be left to the user's
commit path or CI. If a commit hook modifies Markdown during an agent-created
commit, stage the hook changes and retry the commit.

Static typecheck command: Unknown / TODO: verify. No mypy, pyright, or pyre
configuration was detected.

## Token / Output Discipline

Agents must avoid high-output commands unless explicitly requested or necessary
to verify the change. Prefer scoped commands and quiet flags.

Do not run on your own:

- Ruff, formatters, or import sorters.
- Full verbose test suites such as `pytest -s`, `pytest -vv`, coverage runs, or
  prod environment tests.
- Broad log/template dumps such as `docker logs`, `kubectl logs`,
  `kubectl describe`, or unscoped `helm template`.
- Broad repo dumps such as `find .`, `tree`, `ls -R`, unscoped `rg --files`, or
  `cat` on large files.
- Unscoped `git diff`, `git show`, or `git log -p`.
- Dependency audit/outdated commands unless the task is about dependencies.

Use focused file reads, scoped searches, `--stat`, `-q`, and path-specific test
commands instead.

## Architecture Rules

See `documentation/context/architecture.md` and
`documentation/context/module-index.md` for full flow diagrams and module
ownership. Non-negotiable boundaries:

- HTTP routes in `exaflow/controller/http`; DTOs/validation in
  `exaflow/controller/services/api`.
- Controller orchestration in `exaflow/controller/services` (strategies, task
  handlers).
- Worker data loading and UDF execution in `exaflow/worker`.
- Runtime wrappers and specs live in `exaflow/algorithms/exareme3`. Testable
  statistical implementations live in `exaflow/algorithms/fedloom`.
- Exareme3 owns application exception types and message policies. Follow the
  [application error translation](documentation/context/conventions.md#application-error-translation)
  rules; the [library guide](exaflow/algorithms/fedloom/AGENTS.md#exceptions-and-diagnostics)
  owns the library diagnostic contract.
- Organize Exareme3 runtime modules by domain. Keep reports, preprocessing steps,
  and model CV variants beside their related algorithms; do not introduce a
  generic preprocessing folder. `PreprocessingStep` inheritance and the registry
  identify steps independently of their location. Runtime domains may differ
  from Fedloom families when needed; use `--runtime-domain` explicitly.
- Library structure, numerical conventions, diagnostics, and focused checks
  are owned by the [local library guide](exaflow/algorithms/fedloom/AGENTS.md).
- Proto, deployment, and `exadata-validator` package boundaries unchanged without
  documented compatibility impact.

## Coding Conventions

- Match existing Python style: 88-character line length, double quotes,
  and single-line imports. Do not run Ruff manually to enforce this.
- Prefer Pydantic models for API and algorithm request/response data already
  modeled by the repo.
- New code should not be backwards compatible by default. Do not add legacy
  request shapes, aliases, fallback paths, deprecated output fields, compatibility
  shims, or silent normalization for old callers unless the user explicitly asks
  for backwards compatibility.
- Keep algorithm ids lower snake_case and use the same id for module names,
  request names, spec names, tests, fixtures, and docs unless existing display
  docs intentionally differ.
- Keep specification metadata UI-ready: compact standard `label`, one concise
  method-level `desc`, and detailed parent `documentation` for formulas,
  defaults, ranges, options, assumptions, outputs, and reference anchors.
- Keep application algorithm pages under `documentation/algorithms/` focused
  on request parameters, application results, and integration. Link to the
  canonical library method documentation for mathematics and computation.
  Keep distinct runtime contracts in separate pages when variants differ.
- Prefer specification-level validation in `exaflow/algorithms/specifications.py`
  over ad-hoc algorithm checks when the constraint is part of the public
  algorithm contract.
- Preserve config loading through the existing config modules instead of reading
  environment variables ad hoc in business logic.
- Log operational details without printing secrets, raw sensitive datasets, or
  private environment values.
- Tests should be focused first: use standalone tests for core behavior, then
  environment-backed suites only when the changed behavior needs them.

## Forbidden Patterns

- Do not silently swallow exceptions or convert them to vague errors.
- Do not introduce global mutable runtime state unless it matches an existing
  registry/config pattern and is covered by tests.
- Do not read environment variables outside the existing config/settings layer
  unless the current module already owns config loading.
- Do not bypass API DTO validation, worker landscape aggregation, algorithm
  specifications, or execution strategies.
- Do not change public API routes, algorithm request/response shapes, protobufs,
  or Helm values without documenting compatibility impact.
- Do not add production dependencies without explaining why and updating
  lockfiles intentionally.
- Do not hand-edit generated protobuf files without also documenting/regenerating
  the source `.proto` flow.
- Do not leave scaffold placeholders, `NotImplementedError`, `__REPLACE_ME_*__`,
  or unresolved TODOs in completed algorithm work.
- Do not lower privacy thresholds, disable security boundaries, or bypass
  aggregation cleanup as a convenience.
- Do not run destructive cleanup commands against user data or Kubernetes
  resources without explicit confirmation.

## Security and Privacy Rules

- Never commit secrets, tokens, credentials, private keys, cookies, or local
  private environment values.
- Never print secrets or sensitive dataset contents in logs.
- Treat privacy thresholds, privacy configuration, data deletion, migrations,
  external registry credentials, and deployment credentials as human-review
  areas.
- Preserve existing security and privacy boundaries, including worker privacy
  minimum row counts and local-data protection settings.
- Treat `.deployment.toml`, config files under `configs/`, and CI secret usage
  as environment-specific. Do not broaden what is logged or committed.

### Preprocessing minimum-row checks

- Set `check_min_rows=True` when a step fits shared parameters from the current
  rows, such as a pooled scale or PCA components. The worker checks the rows
  entering that step, after any earlier drops and before aggregation.
- Leave `check_min_rows=False` for local work such as dropping rows, imputing
  values locally, or clipping outliers, and for applying fixed rules or saved
  parameters. Enable it for a local step only when an explicit privacy policy
  requires a worker minimum for that step.
- Override `PreprocessingStep.check_min_rows` to enable the check. Each UDF's
  registry flag applies at UDF execution. A worker-level check counts all rows
  on that worker. Apply a separate policy when eligibility is defined per dataset.

### Preprocessing output completeness

- Every preprocessing step other than Missing Values Handler must produce
  complete values in the columns it creates or replaces. Declare new columns
  with `outputs` and replacements with `updated_variables`. The worker checks
  those columns before applying the result and raises `AnalysisExecutionError`
  if any contain missing values. For longitudinal reshaping, the check applies
  to the transformed analysis columns in the paired result.

## PR Expectations

Every agent change should report:

- Summary of the change.
- Files changed.
- Tests and validation commands run.
- Risk assessment, including whether deployment, privacy, API, or data contracts
  are affected. Backwards-incompatible API, request, response, or algorithm
  contract changes are acceptable by default when they keep the new behavior
  simpler and correct; document the break instead of adding compatibility paths.
- Rollback notes when the change affects runtime behavior, deployment, data, or
  public interfaces.

Keep diffs small, preserve existing architecture, and update
`documentation/context/` when conventions, commands, risks, or architecture
change.

## Definition of Done

- The diff is minimal and directly tied to the request.
- Relevant source, tests, configs, and docs were read before editing.
- Public API, algorithm, proto, config, and deployment compatibility impacts are
  documented when touched; do not preserve backwards compatibility unless the
  user explicitly requests it.
- Focused tests passed, or unrun checks are named with the reason and residual
  risk.
- No unrelated user changes were overwritten.
- No speculative features, dependencies, generated artifacts, or formatting churn
  were added.

______________________________________________________________________

## New Algorithm Quickstart

Use `documentation/new-algorithm-setup.md` as the human-facing guide. For agent
work, the canonical path is:

1. Pick a lower snake_case `<algorithm_id>` and choose the implementation
   family using the [library guide](exaflow/algorithms/fedloom/AGENTS.md#architecture-and-interfaces).

1. Run the integration driver once to scaffold and expose the first failing
   gates:

   ```bash
   uv run python .agents/skills/exaflow-algorithm-scaffold/scripts/integrate_new_algorithm.py --repo-root . --algorithm <algorithm_id> --family <family>
   ```

1. Implement the generated files:

   - `exaflow/algorithms/exareme3/<domain>/<algorithm_id>.py`
   - `exaflow/algorithms/fedloom/<family>/<algorithm_id>.py`
   - `tests/standalone_tests/fedloom/<family>/test_<algorithm_id>.py`
   - `tests/prod_env_tests/test_<algorithm_id>.py`
   - `tests/prod_env_tests/expected/<algorithm_id>_expected.json`
   - `documentation/algorithms/<algorithm_id>.md`
   - `exaflow/algorithms/fedloom/docs/<algorithm_id>.md`

1. Re-run the integration driver after edits and keep fixing until it reports
   `"done": true`:

   ```bash
   uv run python .agents/skills/exaflow-algorithm-scaffold/scripts/integrate_new_algorithm.py --repo-root . --algorithm <algorithm_id> --family <family> --skip-scaffold
   ```

1. Use `--strict` only when the prod environment is available and prod
   validation is required.

Runtime placement defaults to the existing module location, then the known
domain mapping or Fedloom family. Pass `--runtime-domain <domain>` to scaffold
and integration commands when a new runtime domain differs from `<family>`.
Keep `--subfolder` for standalone core-test placement. Runtime package
initializers are generated; duplicate wrapper filenames are rejected.

Do not leave scaffold placeholders in new algorithms. `TODO`,
`NotImplementedError`, `__REPLACE_ME_*__` fixture values, missing docs, missing
exports, and validator warnings are incomplete work for new-algorithm mode.

Prompt template for future new-algorithm requests:

```text
Use the exaflow-algorithm-scaffold and exaflow-algorithm-validate skills to
integrate <algorithm_id> as a new federated <family> algorithm in this Exaflow
repo. Do not stop at placeholders. Implement the Exareme3 wrapper, Fedloom
core, registrations, standalone parity tests, prod validation fixture/test, and
algorithm docs. Start with integrate_new_algorithm.py, then rerun it with
--skip-scaffold after edits until it reports "done": true. Use --strict only if
the prod environment is available.
```

______________________________________________________________________

## Deep Dive: Exaflow Algorithm Lifecycle

The pipeline below is what you usually need to reference or debug.

1. **HTTP Request Intake**

   - `run_analysis` posts to `POST /analysis`.
   - FastAPI wiring lives in `exaflow/controller/http/endpoints.py`. FastAPI
     validates the JSON body against `AnalysisRequestDTO`.
     `analysis_service.run_analysis` validates it against enabled specs and
     instantiates a strategy via `get_algorithm_execution_strategy`.

1. **Strategy Selection and Metadata Prep**

   - Exaflow algorithms use `Exareme3Strategy`
     (`exaflow/controller/services/exareme3/strategies.py`). The factory determines
     whether the algorithm or its preprocessing requires aggregation.
   - Strategy pulls metadata through the Worker Landscape Aggregator (datasets,
     variables, CDEs) to validate that inputs exist on every worker.
   - If preprocessing requests longitudinal transforms, it calls
     `prepare_longitudinal_transformation` before algorithm execution.

1. **Algorithm Instantiation**

   - Algorithm classes are discovered by importing modules from
     `EXAREME3_ALGORITHM_FOLDERS`, defaulting to
     `./exaflow/algorithms/exareme3`, and collecting `Algorithm` /
     `PreprocessingStep` subclasses from `exaflow/__init__.py`.
   - Exareme3 specifications are defined in code:
     - Algorithms implement `@classmethod get_specification()`.
     - Preprocessing steps implement `@classmethod get_specification()`.
     - `exaflow.exareme3_algorithm_classes` and
       `exaflow.exareme3_preprocessing_step_classes` are keyed by `spec.name`.
   - Module importing is designed to be idempotent even when
     `EXAREME3_ALGORITHM_FOLDERS` points at non-package folders, avoiding
     duplicate UDF registration.

1. **Flow Engine and Worker Calls**

   - `Exareme3AlgorithmFlowEngineInterface`
     (`exaflow/controller/services/exareme3/algorithm_flow_engine_interface.py`)
     wraps parallel UDF dispatch. It retrieves worker UDF keys through
     `exareme3_registry`, injects preprocessing/raw-input metadata, and runs
     requests concurrently via `WorkerTasksHandler.run_udf` (gRPC client).
   - `FlowerStrategy` uses `WorkerTasksHandler.prepare_flower` to call the
     dedicated `PrepareFlower` RPC. Both worker services load filtered data
     through `exaflow/worker/utils/data_loader.py`.
   - Each UDF is tagged with `@exareme3_udf`
     (`exaflow/algorithms/exareme3/utils/registry.py`), which registers it and
     optionally flags aggregation server support.

1. **Worker Execution Path**

   - Worker gRPC server implementation is in `exaflow/worker/grpc_server.py`.
   - Startup loads DuckDB datasets through
     `duck_db_csv_loader.load_all_csvs_from_data_folder`.
   - Worker-side `run_udf` loads selected data, applies preprocessing steps,
     enforces minimum-row privacy checks, and executes registered UDFs (usually
     through helpers in `exaflow/worker/exareme3/udf_service.py` and
     `exaflow/algorithms/exareme3/library/`).
   - For preprocessing-aware execution, worker-side `run_udf` asks each
     preprocessing step for `required_input_variables()`. For longitudinal
     preprocessing this pulls `dataset`, `subjectid`, and `visitid` through the
     `LongitudinalPreprocessingStep` contract instead of hardcoded worker logic.
   - Results are JSON-serialisable dicts that the controller stitches into the
     algorithm-specific Pydantic model returned by `algorithm.run`.

1. **Aggregation Server**

   - UDFs that need vector aggregation set aggregation metadata in the registry.
   - The shared `aggregation_context` async context manager
     (`exaflow/controller/services/aggregation_context.py`) manages
     `ControllerAggregationClient` Configure and Cleanup for aggregation-backed
     execution. Workers use UDF aggregation clients to push partial vectors and
     retrieve combined results.
   - Service config sits at `exaflow/aggregation_server/config.toml`; start with
     `uv run inv start-aggregation-server`.
   - The strategy must cleanup aggregation context after execution.

1. **Response**

   - Algorithm `.run()` returns a Pydantic model; the strategy serialises it to
     JSON and returns it as the HTTP response body.

______________________________________________________________________

## Working on Algorithms

- **Specs (Exareme3):** Algorithm and preprocessing step metadata shipped to
  clients is defined in code via `get_specification()` returning
  `AlgorithmSpecification` / `PreprocessingStepSpecification`
  (`exaflow/algorithms/specifications.py`). Update the specification method and
  implementation together.
- **Specification labels:** Keep `label` compact, standard, user-facing, and not
  implementation-specific. Prefer labels such as "Logistic Regression",
  "Two-way ANOVA", "Descriptive Statistics", and "K-means"; avoid labels such as
  "Federated Logistic Regression", "Two-way ANOVA (OLS)", or implementation
  helper names.
- **UI-facing descriptions:** Keep algorithm/preprocessing step and parameter
  `desc` values compact and focused on observable method behavior. Algorithm
  and preprocessing `desc` values should be one concise sentence suitable for
  cards/tooltips. Put detailed explanations, formulas, defaults, ranges, option
  lists, assumptions, outputs, and result interpretation in the parent
  `documentation` field.
- **Specification documentation:** Parent `documentation` should describe what
  the method computes, important input interpretation, parameter behavior and
  defaults, output contents, and a careful reference anchor where possible. Use
  "aligned with" or "methodology consistent with" for packages or methods such
  as `statsmodels`, `scipy.stats`, `scikit-learn`, or standard methodology; do
  not claim exact equivalence when defaults or implementation details differ.
- **Algorithm Markdown documentation:** Application pages describe observable
  request parameters/defaults, response fields, and preprocessing/replay
  integration. Derive outputs from the actual wrapper result model. Link to
  library method pages for statistical models, formulas, aggregation flow,
  numerical decisions, reference comparisons, and limitations; do not duplicate
  those explanations in application pages. The local library guide owns the
  structure of canonical method documentation.
- **User-facing terminology:** Do not mention platform or execution-engine terms
  in user-facing spec text, including "Exaflow", "Fedloom", "exareme", "MIP",
  "worker", "engine", "federated implementation", or "aggregation-server-backed".
  Prefer neutral phrasing such as "computed from aggregated sufficient
  statistics without sharing raw data" when privacy-preserving computation is
  relevant.
- **Input labels:** Replace raw variable labels such as `x`, `y`, `var`, or
  `vars` with UI labels such as "Outcome", "Covariates", "Variables",
  "Grouping variable", "Features", or "Additional variables".
- **Parameter descriptions:** Parameter `desc` values should explain what the
  setting does, not restate options, defaults, min/max bounds, requiredness, or
  schema shape. Prefer text like "Clipping strategy for each variable." over
  "Required dictionary mapping variables to strategies." Do not add
  `documentation` to parameter specifications; parameter details belong in the
  parent step or algorithm `documentation`. Omit explicit optional `None`
  specification arguments such as `parameters=None`, `validation=None`,
  `enumslen=None`, `default=None`, `enums=None`, `dict_values_enums=None`,
  `min=None`, and `max=None`.
- **Parameter specifications:** Prefer typed specification validation over
  ad-hoc algorithm checks. For dictionary parameters, use `dict_keys_enums` for
  allowed keys, `dict_values_enums` for allowed categorical values, and
  `dict_values_type` for typed dictionary values such as numeric folds.
- **Lint/import order:** Do not spend agent time manually adjusting import order,
  formatting-only lint, or other purely mechanical style issues. Automated tools
  handle those changes.
- **Implementations:** `exaflow/algorithms/exareme3/*.py` typically defines:
  - A class derived from `Algorithm` (or `PreprocessingStep`) exposing `run` (or
    preprocessing step helpers).
  - `@classmethod get_specification()` returning the typed spec object (prefer
    `from exaflow.algorithms import specifications as specs`).
  - Optional `@classmethod required_input_variables()` for preprocessing steps to
    declare extra columns needed at worker load time.
  - UDF helpers decorated with `@exareme3_udf`.
- **Data helpers:** `metrics.py` and `library/` hold reusable computations;
  also reuse or extend helpers under `exaflow/algorithms/utils` and
  family-specific modules before inlining SQL or math.
- **Controller integration:** Ensure runtime modules live in
  `EXAREME3_ALGORITHM_FOLDERS` so discovery can populate algorithm and
  preprocessing registries.
- **New algorithm setup:** Prefer the scaffold and validation skills over manual
  file creation. They patch common exports, create canonical fixtures/docs, and
  reject incomplete placeholders in new-algorithm mode.

______________________________________________________________________

## Testing and Validation

See `documentation/context/testing.md` for the full validation matrix. Common
entrypoints:

- `uv run pytest -q tests/standalone_tests/fedloom/<family>/test_<algorithm_id>.py`
- `uv run pytest -q tests/prod_env_tests/test_<algorithm_id>.py`

Algorithm integration gates:

- `uv run python .agents/skills/exaflow-algorithm-scaffold/scripts/integrate_new_algorithm.py --repo-root . --algorithm <algorithm_id> --family <family> --skip-scaffold`
- `uv run python .agents/skills/exaflow-algorithm-validate/scripts/validate_algorithms.py --repo-root . --new-algorithm <algorithm_id>`
- Add `--strict` only when prod-env runtime checks should run.

Pytest markers include `slow` and `very_slow`. Focus
on `slow` and `very_slow` when algorithm changes might affect distributed runs.

______________________________________________________________________

## Repo Skills

Use repo-path invocation for shared algorithm skills.

Scaffold and integration gate:

```bash
uv run python .agents/skills/exaflow-algorithm-scaffold/scripts/integrate_new_algorithm.py --repo-root . --algorithm <algorithm_id> --family <family>
uv run python .agents/skills/exaflow-algorithm-scaffold/scripts/integrate_new_algorithm.py --repo-root . --algorithm <algorithm_id> --family <family> --skip-scaffold
```

Scaffold only:

```bash
uv run python .agents/skills/exaflow-algorithm-scaffold/scripts/scaffold_algorithms.py --repo-root . --dry-run
uv run python .agents/skills/exaflow-algorithm-scaffold/scripts/scaffold_algorithms.py --repo-root . --algorithms <algorithm_id> --family <family>
```

Validate required steps:

```bash
uv run python .agents/skills/exaflow-algorithm-validate/scripts/validate_algorithms.py --repo-root .
uv run python .agents/skills/exaflow-algorithm-validate/scripts/validate_algorithms.py --repo-root . --new-algorithm <algorithm_id>
uv run python .agents/skills/exaflow-algorithm-validate/scripts/validate_algorithms.py --repo-root . --new-algorithm <algorithm_id> --strict
```

These skills are versioned in-repo under `.agents/skills/` and are the canonical
workflow for Exareme3 algorithm scaffolding and validation.
