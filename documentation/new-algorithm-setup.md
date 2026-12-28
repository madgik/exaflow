# New Algorithm Setup

This is the fastest supported path for adding a new Exareme3 federated
algorithm to Exaflow. It is written for algorithm developers and Codex agents
working from the repository root.

## What You Need First

- Python dependencies installed with `uv sync --all-groups`.
- A lower snake_case algorithm id, for example `ttest_welch`.
- A Fedloom family, for example `statistics`, `linear_model`,
  `decomposition`, or `naive_bayes`.
- A real statistical contract: input variables, parameters, output fields, and
  at least one expected test case.

Keep the same algorithm id everywhere: module name, specification name,
runtime request name, test names, fixture name, and documentation name.

## One Prompt For Codex

Use this prompt when you want Codex to integrate a new algorithm end-to-end:

```text
Use the exaflow-algorithm-scaffold and exaflow-algorithm-validate skills to
integrate <algorithm_id> as a new federated <family> algorithm in this Exaflow
repo.

Do not stop at placeholders. Implement the Exareme3 wrapper, Fedloom core,
registrations, standalone parity tests, prod validation fixture/test, and
algorithm docs.

Start with:
uv run python .agents/skills/exaflow-algorithm-scaffold/scripts/integrate_new_algorithm.py --repo-root . --algorithm <algorithm_id> --family <family>

After implementation edits, keep rerunning:
uv run python .agents/skills/exaflow-algorithm-scaffold/scripts/integrate_new_algorithm.py --repo-root . --algorithm <algorithm_id> --family <family> --skip-scaffold

Keep fixing until the integration driver reports "done": true. Use --strict
only when the prod environment is available. Return the changed files, commands
run, elapsed time, and any blocker.
```

Example for a statistics algorithm:

```bash
uv run python .agents/skills/exaflow-algorithm-scaffold/scripts/integrate_new_algorithm.py --repo-root . --algorithm ttest_welch --family statistics
```

Concrete prompt example:

```text
Use the exaflow-algorithm-scaffold and exaflow-algorithm-validate skills to
integrate ttest_welch as a new federated statistics algorithm in this Exaflow
repo.

Do not stop at placeholders. Implement the Exareme3 wrapper, Fedloom core,
registrations, standalone parity tests, prod validation fixture/test, and
algorithm docs.

Start with:
uv run python .agents/skills/exaflow-algorithm-scaffold/scripts/integrate_new_algorithm.py --repo-root . --algorithm ttest_welch --family statistics

After implementation edits, keep rerunning:
uv run python .agents/skills/exaflow-algorithm-scaffold/scripts/integrate_new_algorithm.py --repo-root . --algorithm ttest_welch --family statistics --skip-scaffold

Keep fixing until the integration driver reports "done": true. Use --strict
only when the prod environment is available. Return the changed files, commands
run, elapsed time, and any blocker.
```

## Human Workflow

1. Preview the files and integration patches:

   ```bash
   uv run python .agents/skills/exaflow-algorithm-scaffold/scripts/scaffold_algorithms.py --repo-root . --algorithms <algorithm_id> --family <family> --dry-run
   ```

1. Scaffold the algorithm:

   ```bash
   uv run python .agents/skills/exaflow-algorithm-scaffold/scripts/scaffold_algorithms.py --repo-root . --algorithms <algorithm_id> --family <family>
   ```

1. Replace the generated placeholders with real implementation and tests.

1. Run the mechanical integration gate:

   ```bash
   uv run python .agents/skills/exaflow-algorithm-scaffold/scripts/integrate_new_algorithm.py --repo-root . --algorithm <algorithm_id> --family <family> --skip-scaffold
   ```

1. If the prod environment is available, run the strict gate:

   ```bash
   uv run python .agents/skills/exaflow-algorithm-scaffold/scripts/integrate_new_algorithm.py --repo-root . --algorithm <algorithm_id> --family <family> --skip-scaffold --strict
   ```

The gate fails on warnings for new algorithms. Treat every `failed` and `warn`
entry as something to fix before the integration is complete.

## Library and application contracts

Follow the [library guide](../exaflow/algorithms/fedloom/AGENTS.md) for library
implementation, diagnostics, numerical conventions, and method documentation.
Application integration follows
[application error translation](context/algorithms-contracts.md#application-error-translation):
register each consumed reason's exception type and message policy in the shared
translator. Shared worker/controller boundaries handle translation; algorithm
wrappers generally need no additional translation catches.

Canonical method details belong in the library docs. Application algorithm pages
own request parameters/defaults, response fields, and preprocessing/replay
integration, with links to library methods. Document actual library and wrapper
contracts separately, including any different defaults or field names.

Fast and strict validation run the existing convention and translation tests
once and report `fedloom_error_contract`. Its failure prevents integration
completion. The application translation guide includes examples and the focused rerun command.

For existing automation, use `--with-fedloom-core` and `--no-with-fedloom-core`
in scaffold commands. Package-specific scaffold and validator report keys now
use `fedloom` in place of `federated`.

## Files You Normally Implement

| File | Purpose |
| --- | --- |
| `exaflow/algorithms/exareme3/<domain>/<algorithm_id>.py` | Exareme3 wrapper, specification, request parsing, worker UDF orchestration, response model. |
| `exaflow/algorithms/fedloom/<family>/<algorithm_id>.py` | Fedloom statistical implementation that can be tested without the full runtime. |
| `tests/standalone_tests/fedloom/<family>/test_<algorithm_id>.py` | Fast parity tests for the Fedloom core and edge cases. |
| `tests/prod_env_tests/test_<algorithm_id>.py` | Prod validation test wired to Exaflow request fixtures. |
| `tests/prod_env_tests/expected/<algorithm_id>_expected.json` | Non-empty expected fixture with at least one runnable case. |
| `documentation/algorithms/<algorithm_id>.md` | Application contract, integration, and links to library methods. |
| `exaflow/algorithms/fedloom/docs/<algorithm_id>.md` | Canonical library method, API, and numerical behavior. |

The scaffold also patches common integration touchpoints when enabled:

- `exaflow/algorithms/fedloom/<family>/__init__.py`
- `exaflow/algorithms/fedloom/__init__.py`
- `exaflow/algorithms/specifications.py` (`AlgorithmName`)
- `exaflow/algorithms/fedloom/README.md`

If the validator reports a missing symbol in one of those files, either rerun
the scaffold with registration enabled or patch the reported file manually.

## Runtime Domains

Place wrappers, related reports, preprocessing steps, and model CV variants in
their domain folder. A step inherits `PreprocessingStep`; recursive discovery
adds it to the preprocessing registry and `/specifications/preprocessing`
regardless of location. There is no generic preprocessing directory.

Runtime domains and Fedloom families are independent inputs. Outlier reporting
uses `outliers` for its runtime wrapper, Fedloom core, and parity tests.
Encoders use core family `feature_engineering`, and passthrough uses `compose`.
Existing nested wrappers are reused, and ambiguous duplicate filenames fail.
New wrappers default to their known domain mapping or Fedloom family. Override
this with `--runtime-domain <domain>` on both scaffold and integration commands:

```bash
uv run python .agents/skills/exaflow-algorithm-scaffold/scripts/scaffold_algorithms.py --repo-root . --algorithms my_outlier_method --family outliers --runtime-domain outliers --dry-run
```

The scaffold creates the domain package initializer. `--subfolder` affects only
standalone core tests, not runtime placement. Fedloom implementations retain their
domain layout.

## Family Defaults

| Family | Use when | Command option |
| --- | --- | --- |
| Statistics | Tests, descriptive statistics, correlations, distribution checks. | `--family statistics` |
| Linear model | Linear/logistic model style algorithms and regressions. | `--family linear_model` |
| Decomposition | PCA/SVD-like algorithms. | `--family decomposition` |
| Naive Bayes | Naive Bayes classifiers and related probability models. | `--family naive_bayes` |

If the standalone test path should not match the family name, pass
`--subfolder <folder>` to both scaffold and integration commands.

## Validation Commands

Direct new-algorithm validation:

```bash
uv run python .agents/skills/exaflow-algorithm-validate/scripts/validate_algorithms.py --repo-root . --new-algorithm <algorithm_id>
```

Strict validation with prod tests:

```bash
uv run python .agents/skills/exaflow-algorithm-validate/scripts/validate_algorithms.py --repo-root . --new-algorithm <algorithm_id> --strict
```

Focused standalone test:

```bash
uv run pytest -q tests/standalone_tests/fedloom/<family>/test_<algorithm_id>.py
```

Formatting and import-order checks are owned by commit hooks and CI. Agents
do not run Ruff or formatters; the integration and validation tools run focused
tests without invoking them.

## Definition Of Done

- No scaffold placeholders remain in generated target files (`TODO`,
  `NotImplementedError`, `__REPLACE_ME_*__`).
- `get_specification().name` matches the algorithm id.
- Input slots set `types` only. Do not set `types` on input data specifications.
- The algorithm appears in the runtime catalog.
- Exareme3 wrapper and Fedloom core import successfully.
- Standalone parity tests pass.
- Library failures have registered reasons and explicit translation policies,
  and `fedloom_error_contract` passes.
- Prod validation test and expected fixture exist, and the fixture has at least
  one runnable test case.
- Application and Fedloom docs exist.
- New-algorithm validation passes with no failed rows and no warnings.
- The integration driver reports `"done": true`.

## Common Failures

| Failure | Fix |
| --- | --- |
| Subfolder fallback warning | Re-run with `--family <family>` or explicit `--subfolder <folder>`. |
| Runtime catalog membership failure | Check `get_specification().name`, `AlgorithmName`, and module discovery under `exaflow/algorithms/exareme3`. |
| Registration symbol missing | Patch the reported `__init__.py` or rerun scaffold with `--with-registration`. |
| Placeholder check failed | Replace generated `TODO`, `NotImplementedError`, and `__REPLACE_ME_*__` values. |
| Import or format failure in CI | Resolve through the normal commit-hook/CI workflow; agents do not run Ruff manually. |
| Strict prod test failure | Confirm the prod environment is running and expected fixture values match available datasets. |
