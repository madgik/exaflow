# System Architecture & Execution Lifecycle

- **Scope:** Runtime topology, request/fan-out flow, module boundaries, WLA,
  concurrency & thread-pool sizing, disconnect shielding, probes, and shutdown.
- **Key files:** `exaflow/controller/http/{app,endpoints}.py`,
  `exaflow/controller/services/{analysis_service,analysis_execution,controller_shutdown}.py`,
  `exaflow/controller/services/exareme3/{strategies,algorithm_flow_engine_interface}.py`,
  `exaflow/controller/services/worker_landscape_aggregator/worker_landscape_aggregator.py`,
  `exaflow/worker/grpc_server.py`, `exaflow/aggregation_server/server.py`.

## Runtime Topology

Three Python `3.11` services (`controller`, `worker`, optional `aggregation_server`),
plus RabbitMQ (optional in local `config.toml`, required in Helm) and offline
`exadata-validator/`. No frontend lives in this repository.

```mermaid
flowchart TD
  Client["HTTP / RabbitMQ"] --> Ctrl["Controller (FastAPI/Uvicorn, 1 worker, 32-slot pool)"]
  Ctrl --> WLA["WLA snapshot + request validator"]
  Ctrl --> Strat["Exareme3Strategy / Exareme3WithAggregationServerStrategy"]
  Strat -->|Configure / Cleanup (x-aggregation-owner)| Agg["Aggregation Server (gRPC :50051)"]
  Strat --> Engine["Exareme3AlgorithmFlowEngineInterface (parallel fan-out)"]
  Engine -->|RunUdf (JSON bytes)| Workers["Workers (gRPC :5672 + DuckDB)"]
  Workers --> PreUDF["PreprocessingSteps -> @exareme3_udf + lazy_agg -> Fedloom"]
  PreUDF <-->|Aggregate / Unregister (Arrow / JSON)| Agg
```

## Request Lifecycle and UDF Fan-Out Semantics

1. **Intake & admission:** HTTP `POST /analysis` (`16 MiB` limit) validates DTO
   and semantics **before** non-blocking `analysis_slot(wait_for_capacity=False)`
   (`503` if full). RabbitMQ awaits `analysis_slot(wait_for_capacity=True)`
   **before** semantic validation. See
   [api-and-transports.md#analysisrequestdto-and-7-stage-validation-pipeline](api-and-transports.md#analysisrequestdto-and-7-stage-validation-pipeline).
1. **Strategy & aggregation configure:** `get_algorithm_execution_strategy`
   checks `ComponentType.AGGREGATION_SERVER` across the algorithm and all
   requested preprocessing steps. Each execution attempt gets a fresh UUID
   `context_id` (distinct from logical `request_id`). When needed,
   `ControllerAggregationClient` calls `Configure(request_id, num_of_workers,
   context_id)` with `x-aggregation-owner` metadata; `Cleanup` runs in `finally`
   whenever `Configure` succeeded or failed/cancelled mid-flight (never on
   `ALREADY_CONFIGURED`).
1. **Parallel UDF fan-out (`algorithm_flow_engine_interface.py:52-111`, tested by `test_udf_fanout.py:109-219`):**
   - **Zero handlers:** If `self._tasks_handlers` is empty, `run_udf` returns
     `[]` immediately without raising or starting RPCs.
   - **Async dispatch & order preservation:** Starts async `RunUdf` gRPC calls
     on all handlers (no extra threads spawned), registering each future with
     `controller_shutdown.register_inflight_rpc` and collecting completion
     indices via `queue.SimpleQueue`. Results are stored by handler index and
     returned in **handler order** even when workers finish out of order.
   - **Insufficient data skipping:** A worker raising `InsufficientDataError` is
     logged and skipped (`None`); if **all** handlers report insufficient data,
     `run_udf` raises `InsufficientDataError`.
   - **Fail-fast sibling cancellation:** Any other error during dispatch or
     result collection cancels all started/pending sibling calls and translates
     `WorkerClientTimeoutException` -> `WorkerTaskTimeoutError` (`513`) and
     `WorkerClientConnectionError` -> `WorkerUnresponsiveError` (`512`).
1. **Worker execution & response:** Workers run the 12-stage `RunUdf` pipeline
   ([worker-and-aggregation.md#12-stage-worker-runudf-pipeline](worker-and-aggregation.md#12-stage-worker-runudf-pipeline)),
   returning JSON bytes (`json-bytes-v1`). `algorithm.run()` returns a Pydantic
   model serialized via `model_dump_json()`.

## Module Boundaries & Dependency Direction

Downward flow only:
`controller/http` -> `controller/services/api` -> `controller/services` ->
`controller/worker_client` -> `worker/grpc_server` -> `worker/exareme3/udf` ->
`algorithms/exareme3` -> `algorithms/fedloom`.

- **Fedloom isolation:** Never imports from `exaflow` outside
  `exaflow.algorithms.fedloom` (`test_fedloom_import_boundary.py`).
- **Domain-grouped Exareme3:** Algorithms, CV variants, reports, and
  `PreprocessingStep`s live in domain folders (never a generic `preprocessing/`
  folder); base classes + recursive discovery determine roles.
- **Centralized `FedError` translation:** Only `udf_service.py`,
  `analysis_service.py`, and `strategies.py` call `translate_fedloom_error()`.
- **Aggregation server image:** Omits `exaflow/__init__.py` (PEP 420 namespace)
  so algorithm discovery never runs there.

## Worker Landscape Aggregator (WLA)

`worker_landscape_aggregator.py` maintains an immutable snapshot of workers,
data models, datasets, CDEs, and attributes:

- **Discovery (`workers_addresses.py`):** `LOCAL` reads `workers.config_file`
  JSON list; `KUBERNETES` resolves `A` records on comma-separated `workers.dns`
  + `workers.port`.
- **Coalesced refresh:** Background thread runs every
  `worker_landscape_aggregator_update_interval` (`30s` Helm, `3000s` local).
  Periodic loop and `POST /wla` share one `_active_refresh` future under
  `_refresh_lock`; cancelling an HTTP caller does not cancel the refresh.
- **Channel & error handling:** `WorkerClientFactory().retain_only(...)` drops
  removed clients without closing active channels. `WorkerMessageTooLargeError`
  re-raises instead of silently dropping the worker.
- **Startup gate:** `wla.initial_refresh_complete` unblocks RabbitMQ consumer
  connection. Compatibility rules:
  [data-types-and-filters.md#wla-metadata-compatibility-rules](data-types-and-filters.md#wla-metadata-compatibility-rules).

## Concurrency Model and Cross-Service Thread Sizing

Controller runs as **1 Uvicorn worker** (`--workers 1`):

- **Shared analysis pool (`analysis_execution.py`):** One
  `ThreadPoolExecutor(max_workers=max_concurrent_experiments)` (default `32`) +
  event-loop `asyncio.Semaphore` of the same size. HTTP and AMQP share slots
  (AMQP backlogs can cause HTTP `503`).
- **Control-plane isolation:** `/livez`, `/healthcheck`, `/healthcheck/rabbitmq`,
  and `POST /wla` stay off the analysis pool (use asyncio's default executor).
- **Derived downstream pools** (every blocked `RunUdf` holds a worker thread;
  every blocked `Aggregate` holds an aggregation server thread):

| Service | Setting | Formula | Default (`N=32`, `2` workers) |
| --- | --- | --- | --- |
| Controller | `MAX_CONCURRENT_EXPERIMENTS` | `N` | `32` threads, `32` slots, `32` AMQP prefetch |
| Worker | `GRPC_MAX_WORKERS` | `N + 4` (`WORKER_GRPC_SPARE_THREADS = 4`) | `36` threads |
| Aggregation Server | `MAX_GRPC_CONNECTIONS` | `N * worker_count` | `64` threads (zero spare headroom) |

### Client Disconnect Shielding

`run_blocking()` (`analysis_execution.py`) runs `algorithm.run`, `Configure`,
and `Cleanup` wrapped in `asyncio.shield(future)`. On `CancelledError` (client
disconnect or shutdown), it awaits `asyncio.wait([future])` until the thread
finishes before re-raising, ensuring `finally:` aggregation `Cleanup` never
races an active algorithm thread.

## Kubernetes Probes and Shutdown Budget

### Probes

- **Controller:** `startupProbe` & `livenessProbe` -> `GET /livez` (`5s`
  timeout, liveness `failureThreshold: 3`); `readinessProbe` -> `GET /healthcheck`
  (timeout `worker_tasks_timeout`). Dead workers never restart the controller.
- **Worker:** All 3 probes exec `python -m exaflow.worker.healthcheck` (`30s`
  timeout; checks gRPC `"worker" == SERVING` and DuckDB `SELECT 'HEALTHCHECK'`).
- **Aggregation Server:** Native gRPC probe on `50051` (`5s` timeout, service
  `"Aggregation"`).

### Controller Shutdown Sequence (`220s` Pod Grace Period)

Constants live in `exaflow/controller/services/controller_shutdown.py` and match
`kubernetes/values.yaml` (enforced by `test_controller_probes.py` and
`test_kill_controller.py`). `worker_tasks_timeout` is intentionally excluded.

1. **`preStop` (`5s`):** `sleep 5` while Kubernetes removes pod from Endpoints.
1. **Uvicorn drain (`GRACEFUL_TIMEOUT = 120s`):** Closes listen socket on
   `SIGTERM`, drains HTTP requests, cancels stragglers, starts lifespan teardown.
1. **RabbitMQ drain (`<= 25s`):** Stops intake (`operation_timeout <= 5s`),
   awaits active deliveries (`shutdown_drain_timeout <= 20s`).
1. **RPC cancel (`begin_controller_shutdown()`):** Cancels all registered
   in-flight futures (`RunUdf`, `Configure`, WLA metadata RPCs); `Cleanup` is
   never registered.
1. **Teardown:** Join WLA (`SHUTDOWN_CLEANUP_TIMEOUT = 10s`) -> wait for active
   analyses + cleanup (`SHUTDOWN_RPC_CANCEL_TIMEOUT + SHUTDOWN_CLEANUP_TIMEOUT = 15s`)
   -> close analysis pool (`SHUTDOWN_RPC_CANCEL_TIMEOUT = 5s`).
1. **RabbitMQ close (`<= 10s`):** Cancels remaining AMQP tasks (`<= 5s`) and
   closes consumer + publisher connections concurrently (`<= 5s`).

| Constant / Budget | Value | Defined In |
| --- | --- | --- |
| `shutdown_prestop_delay` | `5s` | `kubernetes/values.yaml` |
| `GRACEFUL_TIMEOUT` | `120s` | `controller_shutdown.py`, `Dockerfile`, `tasks.py`, Helm |
| `SHUTDOWN_RPC_CANCEL_TIMEOUT` | `5s` | `controller_shutdown.py`, Helm |
| `SHUTDOWN_CLEANUP_TIMEOUT` | `10s` | `controller_shutdown.py`, Helm |
| `SHUTDOWN_TIMEOUT` (lifespan) | `60s` | `controller_shutdown.py`, Helm |
| `SHUTDOWN_GRACE_MARGIN` | `20s` | `controller_shutdown.py`, Helm |
| Pod `terminationGracePeriodSeconds` | **`220s`** | `5 + 120 + 5 + 10 + 60 + 20` (`exaflow-controller.yaml`) |
| `inv kill-controller` default wait | **`195s`** | `120 + 5 + 10 + 60` (`tasks.py`; override `--stop-timeout` / `CONTROLLER_STOP_TIMEOUT`; restart/cleanup `10s`) |
| RabbitMQ lifespan headroom | `>= 10s` | `3*op_timeout + drain + cleanup + rpc_cancel <= SHUTDOWN_TIMEOUT - 10` |
| Worker `SHUTDOWN_GRACE_SECONDS` | `10s` | `exaflow/worker/grpc_server.py` (`SIGTERM`/`SIGINT`) |
