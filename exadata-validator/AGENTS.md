# Agent Instructions: exadata-validator

Separate `uv`-managed Python `3.11` package (`exadata-validator/`) that
validates Exaflow data-model folders (`CDEsMetadata.json` + CSVs) offline using
DuckDB. Follow root [`AGENTS.md`](../AGENTS.md) first, then these rules.

## Package Surface

- Entrypoints: `exadata-validator` (`validator.commands:entry`) and
  `python -m validator`.
- Single CLI subcommand: `validate-data-model <folder>` with `--threads`,
  `--report-all/--fail-fast` (default `--report-all`), `--format text|html`,
  and `--output` (HTML defaults to `/tmp/exadata-validator-report-<uuid>.html`).
- Exit codes (`validator/exceptions.py:ExitCode`): `0` (`OK`), `64`
  (`USER_ERROR`), `65` (`DB_ERROR`), `66` (`FILE_ERROR`).

## Validation Contract

- **CDE types (`validator/dataelements.py`):** `continuous`, `discrete`,
  `nominal`, `ordinal`, `binary`.
  - Rejects numerical CDEs with enumerations, categorical CDEs with
    `minValue`/`maxValue`, non-finite/boolean/string bounds, fractional
    `discrete` bounds, and duplicate enumeration codes.
  - Enforces signed 32-bit integer codes: `binary` strictly `[0, 1]`,
    `ordinal` contiguous ascending `0..K-1` (`K >= 2`), `nominal` integers
    `>= 1`.
  - Requires `dataset` CDE to be `nominal` with enumerations and unique labels.
- **DuckDB CSV checks (`validator/duckdb_validator.py`, `validator/usecases.py`):**
  - Reads CSVs via `read_csv_auto(..., header=true, all_varchar=true, nullstr=[''])`
    with fused single-scan projections and bound SQL parameters.
  - Enforces folder-wide dataset code uniqueness via
    `TRY_CAST(dataset AS INTEGER)` (not text trim/lower).
  - For longitudinal models, requires `subjectid` and categorical `visitid`
    (non-null) and unique `(subjectid, visitid)` integer pairs.

## Commands

Run from `exadata-validator/`:

```bash
uv sync --all-groups
uv run pytest -q
uv build
python -m validator validate-data-model tests/data/success/data_model_longitudinal_v_1_0
```

## Rules

- Keep dependencies and `uv.lock` isolated from the root package unless the
  root package intentionally changes too.
- Keep validation rules aligned with `exaflow/datatypes.py` and
  `exaflow/worker/utils/duck_db_csv_loader.py` (see
  [`documentation/context/data-types-and-filters.md`](../documentation/context/data-types-and-filters.md)).
- Add or update tests under `exadata-validator/tests/` for every rule change;
  treat CLI output and exit codes as public contracts.
- Do not mix Exaflow service deployment concerns into this package.
