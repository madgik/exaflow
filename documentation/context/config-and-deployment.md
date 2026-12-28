# Configuration, Local Development, Kubernetes/Helm & CI

- **Scope:** Service configs/env vars, `OUTPUT_SIGNING_KEY`, `tasks.py`, CLI
  helpers, Helm chart, Dockerfiles, and CI workflows.
- **Key files:** `exaflow/{controller,worker,aggregation_server}/{__init__.py,config.toml,Dockerfile}`,
  `.deployment.sample.toml`, `tasks.py`, `run_analysis`, `federation_info.py`,
  `kubernetes/{values.yaml,templates/*}`, `.github/workflows/*`.

## Service Configuration Reference

Each service reads its `*_CONFIG_FILE` override or packaged `config.toml` via
`envtoml`.

### Controller (`EXAFLOW_CONTROLLER_CONFIG_FILE` -> `exaflow/controller/config.toml`)

| TOML Key | Env Var | Default / Normalizer |
| --- | --- | --- |
| `node_identifier`, `federation` | `NODE_IDENTIFIER`, `FEDERATION` | Log tags |
| `log_level`, `framework_log_level` | `LOG_LEVEL`, `FRAMEWORK_LOG_LEVEL` | Blank/`None` -> `"INFO"` |
| `deployment_type` | `DEPLOYMENT_TYPE` | `"LOCAL"` or `"KUBERNETES"` |
| `worker_landscape_aggregator_update_interval` | `WORKER_LANDSCAPE_AGGREGATOR_UPDATE_INTERVAL` | Helm `30s`; local sample `3000s` |
| `worker_tasks_timeout` | `WORKER_TASKS_TIMEOUT` | Helm `300s`; local sample `180s` |
| `max_concurrent_experiments` | `MAX_CONCURRENT_EXPERIMENTS` | Default `32` (`>= 1`) |
| `output_signing_key` | `OUTPUT_SIGNING_KEY` | Default `""` (fails closed); non-empty must be Base64 `>= 32` bytes (`SecretBytes`) |
| `[workers].config_file`, `dns`, `port` | `WORKERS_CONFIG_FILE`, `WORKERS_DNS`, `WORKERS_PORT` | `LOCAL` JSON file; `KUBERNETES` DNS + port `5672` |
| `[aggregation_server].enabled`, `dns` | `AGGREGATION_SERVER_ENABLED`, `AGGREGATION_SERVER_DNS` | Agg server toggle & target |
| `[grpc].max_message_mb` | `GRPC_MAX_MESSAGE_MB` | `100` MiB (`>= 1`) |
| `[rabbitmq].*` | `RABBITMQ_ENABLED` (`false`), `RABBITMQ_URL` (`""`), `RABBITMQ_REQUEST_QUEUE` (`exaflow.analysis.requests`), `RABBITMQ_DEAD_LETTER_QUEUE` (`exaflow.analysis.dead`), `RABBITMQ_MAX_RESULT_BYTES` (`16777216`), `RABBITMQ_QUEUE_MAX_BYTES` (`268435456`), `RABBITMQ_REPLY_TTL_MS` (`86400000`), `RABBITMQ_DEAD_LETTER_TTL_MS` (`604800000`), `RABBITMQ_OPERATION_TIMEOUT` (`5`), `RABBITMQ_PUBLISH_TIMEOUT` (`30`), `RABBITMQ_SHUTDOWN_DRAIN_TIMEOUT` (`20`) | Ignored when `enabled=false`; strict bounds when `enabled=true` |

### Worker (`EXAFLOW_WORKER_CONFIG_FILE` -> `exaflow/worker/config.toml`)

| TOML Key | Env Var | Default / Normalizer |
| --- | --- | --- |
| `identifier`, `federation`, `data_path` | `WORKER_IDENTIFIER`, `FEDERATION`, `DATA_PATH` | `Dockerfile` sets `DATA_PATH="/opt/data"` |
| `log_level`, `framework_log_level` | `LOG_LEVEL`, `FRAMEWORK_LOG_LEVEL` | Blank/`None` -> `"INFO"` |
| `[duckdb].path` | `DUCKDB_PATH` | `<data_path>/data_models.duckdb` |
| `[privacy].minimum_row_count` | *(literal `10`)* | Not env-driven; override via custom config file |
| `[privacy].protect_local_data` | `PROTECT_LOCAL_DATA` | Unused in runtime |
| `[worker_tasks].tasks_timeout` | `WORKER_TASKS_TIMEOUT` | Fallback `120s` (agg client & `healthcheck.py`) |
| `[grpc].ip`, `port`, `max_workers`, `max_message_mb` | `GRPC_IP`, `GRPC_PORT` (`50051`), `GRPC_MAX_WORKERS` (`10`), `GRPC_MAX_MESSAGE_MB` (`100`) | `max_message_mb < 1` raises `ValueError` |
| `[aggregation_server].enabled`, `dns` | `AGGREGATION_SERVER_ENABLED`, `AGGREGATION_SERVER_DNS` | `enabled` unused; blank `dns` -> `172.17.0.1:50051` |

### Aggregation Server (`AGG_SERVER_CONFIG_FILE` -> `exaflow/aggregation_server/config.toml`)

`port` (`PORT`, `50051`), `max_grpc_connections` (`MAX_GRPC_CONNECTIONS`, `10`),
`max_wait_for_aggregation_inputs` (`MAX_WAIT_FOR_AGGREGATION_INPUTS`, `60s`),
`log_level` (`LOG_LEVEL`, `"INFO"`), `max_message_mb` (`GRPC_MAX_MESSAGE_MB`,
`100`). *(Blank `""` on the first 3 int vars crashes import.)*

`EXAREME3_ALGORITHM_FOLDERS` overrides algorithm discovery (comma-separated;
default `exaflow/algorithms/exareme3`).

### Controller Output Signing (`OUTPUT_SIGNING_KEY`)

```bash
set +x
export OUTPUT_SIGNING_KEY="$(uv run python -c 'import base64, secrets; print(base64.b64encode(secrets.token_bytes(32)).decode())')"
```

- All controller replicas must share one key; never mount on workers.
- Kubernetes `output_signing` (`existing_secret: exaflow-output-signing`,
  `signing_key_key: signing-key`) uses `optional: true`: missing Secret lets
  controller start while signing/replay fails closed; invalid non-empty key
  blocks startup.
- Key rotation invalidates existing signed replay payloads (no old-key fallback).

## Local Development (`tasks.py` & CLIs)

```bash
uv sync --all-groups
cp .deployment.sample.toml .deployment.toml
uv run inv create-configs && uv run inv deploy   # or --no-install-dep
```

`inv create-configs` generates `configs/{controller,workers,aggregation_server}`
using `grpc.max_workers = max_concurrent_experiments + 4` and
`max_grpc_connections = max_concurrent_experiments * num_workers`. Logs write to
`/tmp/exaflow/*.out`.

| Task (`tasks.py`) | Action & Key Flags |
| --- | --- |
| `create-configs` | Generate `configs/` from `.deployment.toml` |
| `install-dependencies` | `uv sync --all-groups` |
| `structure-data` | Run `tests/worker_data_paths_builder.py` -> `tests/test_data/.data_paths/` (`--worker`) |
| `create-duckdb` | Delete worker DuckDB file so startup rebuilds it (`--worker`) |
| `deploy` | Full local stack (`--no-install-dep`, `--log-level`, `--framework-log-level`, `--exareme3-algorithm-folders`, `--no-structure-data`) |
| `start-controller` | Kill (`10s`) + Uvicorn `--workers 1 --timeout-graceful-shutdown 120` (`--detached`, `--exareme3-algorithm-folders`) |
| `kill-controller` | `SIGTERM` -> poll `0.5s` -> `SIGKILL` after `195s` (`--stop-timeout` / `CONTROLLER_STOP_TIMEOUT`) |
| `start-worker` | Start worker(s), wait up to `120s` for startup load log (`--worker`, `--all`, `--detached`, `--framework-log-level`, `--exareme3-algorithm-folders`) |
| `kill-worker` | `kill -9` worker(s) (`--worker`, `--all`, `--silence`) |
| `start-aggregation-server`, `kill-aggregation-server` | Restart (`--detached`) / `kill -9` agg server |
| `update-wla` | `POST http://localhost:<port>/wla` |
| `attach` | Tail service log (`--controller`, `--worker <id>`) |
| `cleanup` | Stop services + delete `.data_paths`, `/tmp/exaflow`, `/tmp/cleanup_entries` (**destructive**) |

- **`./run_analysis`:** Hardcoded `http://127.0.0.1:5100/analysis`; flags `-a`,
  `-y`, `-x`, `-d`, `-m`, `-p KEY VAL`, `--preprocessing-json`, `-n/--dry-run`,
  `--doc`; supports piped JSON stdin.
- **`federation_info.py`:** `uv run python federation_info.py
  show-controller-audit-entries [--logfile PATH]` parses the 7 controller audit
  events.

## Kubernetes and Helm Chart

Chart directory: `kubernetes/`.

Chart `exaflow` (`apiVersion: v2`; see
[`kubernetes/AGENTS.md`](../../kubernetes/AGENTS.md) for template commands):

- **Controller:** `Deployment` (`replicas: 1`, port `5000`, `LoadBalancer` +
  `nodePort: 30000` when `not managed_cluster`), headless
  `exaflow-workers-service:5672`, `terminationGracePeriodSeconds: 220`,
  `output_signing` (`optional: true`), **mandatory** `RABBITMQ_ENABLED="true"` +
  non-optional `exaflow-rabbitmq` Secret (`url`). Byte/ms env vars use `int64`.
- **Workers:** `StatefulSet/exaflow-localworker` (`worker_count: 2`,
  `GRPC_MAX_WORKERS = max_concurrent_experiments + 4`, `emptyDir` DuckDB; CSVs
  via `hostPath` when `managed_cluster: false` else `4Gi` RWX CephFS PVC).
- **Aggregation Server:** `Deployment` + `ClusterIP` `exaflow-aggregation-service:50051`
  (`MAX_GRPC_CONNECTIONS = worker_count * max_concurrent_experiments`).
- **Node selectors (`managed_cluster: false`):** `master: "true"` (controller &
  agg server), `worker: "true"` (workers).

## Dockerfiles & GitHub Actions Workflows

All 3 Dockerfiles use `python:3.11.18-slim-trixie` + `uv:0.13.5` as `appuser`
(`10001`): `controller` (`--group controller`, strips `worker`), `worker`
(`--group worker`, strips `controller`, `exec` via `bootstrap.sh`),
`aggregation_server` (`--only-group aggregation-server`, omits
`exaflow/__init__.py` to skip algorithm discovery).

All workflows use Python `3.11`, `uv` `0.13.5`, `permissions: contents: read`,
full-SHA pinned Actions, `persist-credentials: false`:

| Workflow (`.github/workflows/...`) | Trigger | Runs |
| --- | --- | --- |
| `lint.yml` | push/PR `master` | `ruff check --select I` & `ruff format --check` |
| `standalone_tests.yml` | push/PR `master` | `pytest -q -n auto --dist worksteal --cov=exaflow tests/standalone_tests` + Qlty |
| `algorithm_validation_tests.yml` | push/PR `master` | 1-node full (`-n 16`) + 5-node filtered (`input1 and not input1-`) |
| `prod_env_tests.yml` | push/PR `master` | `docker-bake.hcl` -> local registry `:5001` -> kind 1+3 -> RabbitMQ `4.4.1` + Helm -> `prod_env_tests` + isolated `RABBITMQ_TEST_RECOVERY=1` |
| `exadata_validator.yml` | push/PR `master` (`exadata-validator/**`) | `pytest -q`, `uv build`, wheel CLI smoke test |
| `publish_{dev,staging}_images.yml` | push `master` / `staging-{b,c}` | Docker Hub (`:dev` or `:<branch>[-<sha>]`, no CI cache) |
| `publish_images.yml` | release `published` | Docker Hub + EBRAINS Harbor (all 3 images, no CI cache) |
| `publish_exadata_validator.yml` | release `published` | `uv version`, `uv build`, `twine check`, `uv publish` to PyPI |
| `ebrains.yml` | push `master` / tags | Mirror to `gitlab.ebrains.eu/hbp-mip/Exareme2.git` |
