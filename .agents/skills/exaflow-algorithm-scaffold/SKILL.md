---
name: exaflow-algorithm-scaffold
description: "Scaffold and fully integrate new Exaflow Exareme3 algorithms end-to-end. Use when asked to add, create, implement, or integrate a new algorithm (for example Levene's test), including code, tests, docs, and validation."
---

# Exaflow Algorithm Scaffold

Use this skill for end-to-end algorithm integration. Do not stop at placeholders unless the user explicitly asks for placeholder-only output.

Human-facing setup guide: `documentation/new-algorithm-setup.md`.

Read the [library guide](../../../exaflow/algorithms/fedloom/AGENTS.md)
for library architecture, diagnostics, numerical conventions, and canonical method
documentation. For application integration, follow
[application error translation](../../../documentation/context/algorithms-contracts.md#application-error-translation).
Application consumers register message/type policies; shared worker/controller
boundaries handle translation.

## Default Execution Policy

1. Scaffold missing files for the target algorithm.
1. Implement algorithm logic in `exaflow/algorithms/exareme3/<domain>/<algorithm>.py`.
1. Implement Fedloom core in `exaflow/algorithms/fedloom/<family>/<algorithm>.py`.
1. Implement standalone test coverage in `tests/standalone_tests/fedloom/<family>/test_<algorithm>.py`.
1. Implement prod validation test and expected fixture in `tests/prod_env_tests`.
1. Implement or update docs under `documentation/algorithms/` and `exaflow/algorithms/fedloom/docs/`.
1. Run validation with `$exaflow-algorithm-validate` (fast, then strict when requested).

## Execution-First Contract

Agents using this skill must keep working until the Definition of Done is met or a concrete blocker is proven by a failing command.

Definition of Done:

- Scaffold command has run successfully.
- All generated placeholder text is replaced (`TODO`, `NotImplementedError`,
  `__REPLACE_ME_*__`).
- Exareme3 wrapper and Fedloom core import successfully.
- New algorithm code should not be backwards compatible by default. Do not add
  legacy request shapes, aliases, fallback paths, deprecated output fields,
  compatibility shims, or silent normalization for old callers unless the user
  explicitly asks for backwards compatibility.
- `get_specification()` input slots set `types` (`StatType`) only; do not add
  removed storage-type or `stattypes` fields on `InputDataSpecification`.
- `get_specification()` uses UI-ready metadata: compact standard `label`, one
  concise method-level `desc`, and detailed parent algorithm/preprocessing step
  `documentation` for formulas/defaults/ranges, option lists, assumptions,
  parameter mechanics, outputs, and careful reference anchors.
- Canonical method documentation lives in `exaflow/algorithms/fedloom/docs/`
  and follows the library guide. Application pages under
  `documentation/algorithms/` document request parameters/defaults, response
  fields, and preprocessing/replay integration, linking to library methods.
  Application outputs match the wrapper's actual Pydantic response model.
- User-facing spec text avoids platform/execution terms such as `Exaflow`,
  `Fedloom`, `exareme`, `MIP`, `worker`, `engine`, `federated implementation`, and
  `aggregation-server-backed`. Use neutral wording such as "computed from
  aggregated sufficient statistics without sharing raw data" where relevant.
- Input labels are UI-facing, not raw identifiers such as `x`, `y`, `var`, or
  `vars`; prefer labels like `Outcome`, `Covariates`, `Variables`, `Features`,
  `Grouping variable`, or `Additional variables`.
- Parameter `desc` values explain what the setting does, not schema shape. Do
  not repeat options/defaults/min/max/requiredness. Do not add parameter-level
  `documentation`; put parameter details in the parent `documentation`.
- Parameter specs use typed validation (`dict_keys_enums`, `dict_values_enums`,
  `dict_values_type`) instead of duplicating shape/type checks in algorithm
  runtime code.
- Omit explicit optional `None` specification arguments such as
  `parameters=None`, `enumslen=None`, `default=None`,
  `enums=None`, `dict_values_enums=None`, `min=None`, and `max=None`.
- Standalone parity test exists and passes.
- Library-authored failures use `FedError` subclasses with `FedErrorReason`
  members, and every reason has an explicit Exareme3 exception/message policy.
- The validator's `fedloom_error_contract` check passes. A library failure
  does not automatically become `BadUserInput`; keeping a diagnostic requires
  an explicit `KEEP_MESSAGE` policy.
- Prod validation test and non-empty expected fixture exist.
- Registration touchpoints and docs are patched.
- `validate_algorithms.py --new-algorithm <name>` passes with no warnings.
- Focused standalone `pytest` passes. Ignore import order, formatting-only lint,
  and other purely mechanical style issues; automated tools handle them.

Checkpoint responses are only acceptable when they include a failing command, its error summary, and the next concrete fix.

## Watchdog Policy

If a delegated agent has no meaningful file diff or command result after 5-8 minutes, interrupt it and run the integration driver below. After two stalled cycles, stop delegating and finish locally from the driver report.

## Commands

Mechanical integration gate runner:

```bash
uv run python .agents/skills/exaflow-algorithm-scaffold/scripts/integrate_new_algorithm.py --repo-root . --algorithm my_new_algorithm --family statistics
```

After implementation edits are already present:

```bash
uv run python .agents/skills/exaflow-algorithm-scaffold/scripts/integrate_new_algorithm.py --repo-root . --algorithm my_new_algorithm --family statistics --skip-scaffold
```

Scaffold one new algorithm with family-aware integration patches:

```bash
uv run python .agents/skills/exaflow-algorithm-scaffold/scripts/scaffold_algorithms.py --repo-root . --algorithms my_new_algorithm --family statistics
```

Plan-only / impact preview:

```bash
uv run python .agents/skills/exaflow-algorithm-scaffold/scripts/scaffold_algorithms.py --repo-root . --algorithms my_new_algorithm --family statistics --dry-run
```

Scaffold explicit standalone subfolder (overrides family inference):

```bash
uv run python .agents/skills/exaflow-algorithm-scaffold/scripts/scaffold_algorithms.py --repo-root . --algorithms my_new_algorithm --subfolder linear_model
```

## CLI Contract

Runtime wrappers, related reports, preprocessing steps, and model CV variants
are grouped by domain. Steps inherit `PreprocessingStep` and remain visible in
the preprocessing registry and specification endpoint, regardless of folder.
The shared `.agents/skills/algorithm_layout.py` resolves existing nested modules
and rejects duplicates. For new wrappers, `--runtime-domain` overrides the known
domain mapping or family default. For example, `outlier_report` uses `outliers`
for both its runtime domain and Fedloom family. `--subfolder` controls only
standalone core-test placement. Keep package initializers for canonical imports.
Formatting and import-order checks belong to commit hooks and CI; integration
gates run validation and focused tests without invoking Ruff.

- Target selection:
  - `--algorithms` for explicit target names.
  - `--all` for runtime-catalog targets.
  - One of the above is required.
- New options:
  - `--family`, `--runtime-domain`, `--subfolder`.
  - `--with-fedloom-core/--no-with-fedloom-core`.
  - `--with-registration/--no-with-registration`.
  - `--with-doc-index/--no-with-doc-index`.
  - `--with-sample-fixture/--no-with-sample-fixture`.
- Deterministic standalone placement:
  - `--subfolder` if provided.
  - Else family-derived subfolder.
  - Else `_generated` with warning in JSON report.
- Overwrite policy: never overwrite existing files.

## Mandatory New Federated Algorithm Checklist

1. Run scaffold with `--algorithms <name>` and `--family <family>`.
1. Implement Exareme3 wrapper logic in `exaflow/algorithms/exareme3/<domain>/<name>.py`.
1. Prefer one clear current request/response contract; do not add backwards
   compatibility behavior unless explicitly requested.
1. Write `get_specification()` text for the UI: use compact standard labels,
   one concise method-level `desc`, and parent `documentation` for formulas,
   defaults, ranges, strategy options, assumptions, outputs, result
   interpretation, and reference anchors. Parameter `desc` values should say
   what the setting does rather than restating schema shape, options, defaults,
   min/max bounds, or requiredness. Avoid advisory "when to use" language unless
   it is required product copy.
1. Implement Fedloom core in `exaflow/algorithms/fedloom/<family>/<name>.py`.
1. Register each failure reason and its Exareme3 translation policy following
   the canonical error contract; require `fedloom_error_contract` to pass.
1. Confirm registration patches:
   - `exaflow/algorithms/fedloom/<family>/__init__.py`
   - `exaflow/algorithms/fedloom/__init__.py`
   - `exaflow/algorithms/specifications.py` (`AlgorithmName`)
   - `exaflow/algorithms/fedloom/README.md`
1. Replace scaffold placeholders in standalone and prod tests.
1. Populate expected fixture with at least one runnable test case.
1. Run validate fast mode, then strict mode when requested.

## Family Cookbook

- `statistics`:

```bash
uv run python .agents/skills/exaflow-algorithm-scaffold/scripts/scaffold_algorithms.py --repo-root . --algorithms my_stat_algo --family statistics
```

- `linear_model`:

```bash
uv run python .agents/skills/exaflow-algorithm-scaffold/scripts/scaffold_algorithms.py --repo-root . --algorithms my_linear_algo --family linear_model
```

- `decomposition`:

```bash
uv run python .agents/skills/exaflow-algorithm-scaffold/scripts/scaffold_algorithms.py --repo-root . --algorithms my_decomp_algo --family decomposition
```

- `naive_bayes`:

```bash
uv run python .agents/skills/exaflow-algorithm-scaffold/scripts/scaffold_algorithms.py --repo-root . --algorithms my_nb_algo --family naive_bayes
```

## Troubleshooting

- Import failure in generated module:
  - Verify `exaflow/algorithms/exareme3/<domain>/<algorithm>.py` imports and class names.
- Subfolder fallback warning:
  - Re-run with explicit `--family` or `--subfolder`.
- Registration missing symbol:
  - Re-run scaffold with `--with-registration`.
- Ruff format/import failures:
  - Ignore import order and formatting-only lint. Automated tools handle these
    mechanical edits.
- Strict mode fails in prod tests:
  - Ensure environment prerequisites and fixture values are realistic for available datasets.

## Output Schema

Each scaffold report entry includes:

- `algorithm`
- `phase`
- `check`
- `status`
- `severity` (`pass|warn|failed`)
- `message`
- `next_action`
- `path`

Read `references/templates.md` for file placement and template rules.
