# Security, Privacy Boundaries & Release Risk Register

- **Scope:** Human-review gates, privacy/signing threat boundaries, CI/SQL
  hardening, coordinated rollout matrix, and domain review checklist.

## High-Risk Areas & Human Review Gates

| Area | Primary Risk | Safeguard / Boundary | Human Review |
| --- | --- | --- | --- |
| Worker `minimum_row_count` | Small-cohort statistics can re-identify participants | Literal `10` in `worker/config.toml`; checked per opted-in step & UDF (worker-wide rows; per-dataset masking is separate) | **Yes** |
| K-means release & replay | Small-cohort centroids or downstream groups can leak measurements | Server-side min-cohort + interval counts; controller HMAC-SHA256 `output_signing_key` authenticates centers & `input_fingerprint` (signing is not privacy or authz) | **Yes** |
| Fitted scalers (`standard`/`minmax`/`maxabs`/`robust`) | Paired source/scaled summaries can reveal masked groups' influence | All 4 set `check_min_rows = True` before aggregation | **Yes** |
| `OUTPUT_SIGNING_KEY` | Compromise allows forged replays (not patient decryption); rotation invalidates old replays | Controller-only `SecretBytes` (`>= 32` decoded bytes); missing fails closed; invalid blocks startup | **Yes** |
| Public API & algorithm specs | Form/DTO/`StatType`/status breaks impact MIP UI/backend | `GET /specifications/*`, `GET /cdes_metadata`, `AnalysisRequestDTO` | **Yes** (breaking) |
| Protobuf & internal RPCs | Wire mismatch breaks controller/worker/agg-server calls | `worker.proto`, `aggregation_server.proto`, `context_id`, `ABORTED` (`462`) | **Yes** |
| Aggregation lifecycle | Missing `Cleanup` or wrong token leaks contexts / stalls workers | `finally:` cleanup + `x-aggregation-owner`, tombstones, `24h` TTL | **Yes** |
| DuckDB loader & filters | SQL injection, silent coercion, model collision | Quoted SQL identifiers, bound `?` params, SQL regex/range on `binary`/`ordinal`, preflight collision check | **Yes** |
| RabbitMQ & `ReplyCache` | Backlog -> HTTP `503`; broker alarms; URL leaks | Dual connections, passive reply check, cache caps (`300s`/`128`/`64 MiB`), URL redaction | **Yes** |
| Helm & CI publishing | Broken probes/grace, missing Secrets, supply-chain exposure | Probe/grace parity tests, full-SHA pinned Actions, `contents: read`, no CI build cache on publish | **Yes** |
| Scientific stack updates | Subtle numerical drift in fixtures/results | `pyproject.toml` pins `statsmodels < 0.15` (Tukey HSD drift) & `python-dateutil < 3` | **Yes** (major) |
| `exadata-validator` | Breaks external CLI users or PyPI release | Separate `uv.lock`, wheel smoke test in CI | **Yes** (CLI/release) |

## Coordinated Multi-Service Rollout Matrix

No wire-compatibility shims exist; upgrade and roll back affected services from
the **same revision**:

| Change Area | Must Upgrade / Roll Back Together | Data / Secret Impact |
| --- | --- | --- |
| `worker.proto`, `RunUdf` format, `StatType`/integer codes | Controller + Workers | Recode/revalidate mounted data models if CDE schema changes |
| `aggregation_server.proto`, `context_id`, `x-aggregation-owner`, reductions | Controller + Workers + Aggregation Server | None |
| Exareme3 domain moves, UDF keys, collective op order, HTTP `462` (`ABORTED`) | Controller + Workers | Clients must handle `462` / `AnalysisExecutionError` |
| `OUTPUT_SIGNING_KEY` rotation | All Controller replicas | Invalidates previously signed K-means replays |
| Helm chart updates (`exaflow-rabbitmq`, probes, shutdown keys) | Manifests + all 3 services | Provision `exaflow-rabbitmq` Secret before `helm install` |

## Hardening & Review Checklist

- [ ] **Boundaries:** Zero Fedloom imports outside `exaflow.algorithms.fedloom`;
  no ad-hoc `os.getenv`; no legacy compat shims unless requested.
- [ ] **Errors:** Every new `FedErrorReason` mapped in `_TRANSLATIONS`; no raw
  observations in messages; `fedloom_error_contract` passes.
- [ ] **Privacy & logs:** `check_min_rows` and output completeness set properly;
  no raw data, RabbitMQ URLs, or keys logged (`safe_log_value` for request IDs;
  watch `udf_service.py` `TypeError` quirk in
  [gotchas-and-invariants.md#worker-and-duckdb](gotchas-and-invariants.md#worker-and-duckdb)).
- [ ] **Concurrency & lifecycle:** `Cleanup` stays in `finally`; blocking
  controller work respects `analysis_slot`/`run_blocking` and shutdown budgets;
  collectives stay lock-step on empty/uneven partitions.
- [ ] **CI & contracts:** External Actions full-SHA pinned; regenerated proto
  stubs match `.proto`; expected fixtures only changed for justified behavior;
  affected `documentation/context/` pages updated.
