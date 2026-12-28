# HTTP API, RabbitMQ Transport & gRPC/Protobuf Contracts

- **Scope:** All 13 FastAPI routes, request DTO & 7-stage validation, HTTP
  status mapping, RabbitMQ AMQP transport, protobuf schemas/regeneration, and
  gRPC status translation.
- **Key files:** `exaflow/controller/http/{endpoints,error_handlers,request_body_limit}.py`,
  `exaflow/controller/services/api/`, `exaflow/controller/services/rabbitmq/`,
  `exaflow/controller/worker_client/app.py`, `exaflow/protos/`,
  `exaflow/grpc_options.py`.

## FastAPI HTTP Endpoints

`FastAPI(docs_url=None, redoc_url=None, openapi_url=None)` with
`RequestBodyLimitMiddleware` (`MAX_REQUEST_BODY_BYTES = 16 MiB`).

| Method | Path | Purpose | Analysis Pool? |
| --- | --- | --- | --- |
| `POST` | `/analysis` | Validate & execute `AnalysisRequestDTO`; returns JSON result | Yes (fail-fast `503`) |
| `GET` | `/specifications/inputdata` | Common source inputdata spec (`AnalysisInputDataSpecificationsDTO`) | No |
| `GET` | `/specifications/preprocessing` | Enabled preprocessing step specs | No |
| `GET` | `/specifications/algorithms` | Enabled algorithm specs | No |
| `GET` | `/datasets` | `{data_model: [dataset_label, ...]}` | No |
| `GET` | `/datasets_locations` | `{data_model: {dataset_label: worker_id}}` | No |
| `GET` | `/datasets_variables` | `{data_model: {dataset_label: [var, ...]}}` | No |
| `GET` | `/cdes_metadata` | Per-model CDEs; categorical `enumerations` as ordered `[{"code": int, "label": str}]` | No |
| `GET` | `/data_models_attributes` | `{data_model: {tags, properties}}` | No |
| `POST` | `/wla` | Coalesced WLA refresh (`200` empty) | No |
| `GET` | `/healthcheck` | Worker gRPC `Healthcheck(check_db=False)` fan-out (K8s readiness) | No |
| `GET` | `/livez` | Process liveness/startup probe (`200` empty, ignores workers) | No |
| `GET` | `/healthcheck/rabbitmq` | JSON `{enabled, connected, consuming, active_jobs, last_error}` (`200`/`503`) | No |

## `AnalysisRequestDTO` and 7-Stage Validation Pipeline

- **DTO (`services/api/analysis_request_dtos.py`, all nested `extra="forbid"`):**
  `request_id: Optional[RequestID]` (`^[A-Za-z0-9_-]{1,128}$`),
  `inputdata: {data_model, datasets (min 1, labels), validation_datasets?, filters?, variables}`,
  `preprocessing?: [{name, variables (min 1), parameters}]`,
  `algorithm: {name, x?, y?, parameters?}`.
- **Semantic validation (`services/api/analysis_request_validator.py`):**
  1. `algorithm.name` enabled (else `BadRequest` `400`).
  1. `data_model` in WLA (else `BadUserInput` `460`).
  1. Base inputdata: datasets exist, `validation_datasets` matches
     `requires_validation_datasets` with no overlap, `validate_filter` (`400`),
     unique non-empty `variables` exist in CDEs.
  1. `algorithm_specs.required_preprocessing` present in requested steps.
  1. Ordered preprocessing replay: `dataset_codes()` maps labels -> ints; each
     step validates existence, variable uniqueness/`requires_all`/counts/`StatType`/
     enumerations, step `required_preprocessing`, params +
     `variable_coverage_parameter`, `validate_output_collisions`,
     `step.validate_params` (incl. K-means HMAC verify), `transform_variables`,
     `transform_metadata`, `validate_output_metadata`.
  1. Algorithm `x`/`y` (on transformed CDEs): no duplicates/overlap, count
     bounds, strict 1-to-1 `StatType`.
  1. Algorithm parameters: rejects unknown names, blanks, empty lists/dicts,
     bools for numeric types; enforces `multiple`, `enums`, `dict_keys_enums`,
     `dict_values_type` (`FILTER`), `dict_values_enums`, `min`/`max`.

## HTTP Error and Status Mapping

Source: `exaflow/controller/http/error_handlers.py`. All registered handlers
return **`PlainTextResponse`** (incl. `422`: `"Request malformed:\n<loc>: <msg>..."`).

| HTTP | Exception(s) | Client Body |
| --- | --- | --- |
| `400` | `BadRequest`, `FilterError` | Error message |
| `413` | `RequestBodyTooLargeError`, `WorkerMessageTooLargeError` | Body `> 16 MiB` or gRPC `> GRPC_MAX_MESSAGE_MB` |
| `422` | `RequestValidationError` | Plain-text `"Request malformed:\n..."` |
| `460` | `BadUserInput`, `DataModelUnavailable`, `DatasetUnavailable` | Actionable user message |
| `461` | `InsufficientDataError` | Fixed generic message (`INSUFFICIENT_DATA_ERROR_MESSAGE`) |
| `462` | `AnalysisExecutionError` | Safe computational-failure text (no user blame) |
| `500` | Unhandled (`RuntimeError`, `ValueError`, `KeyError`, `/healthcheck` worker errors) | Starlette default `500` |
| `503` | `AnalysisCapacityExceeded`, `ControllerShuttingDownError` (also unhealthy `/healthcheck/rabbitmq` JSON) | Capacity full or shutting down |
| `512` | `WorkerUnresponsiveError` | Translated `WorkerClientConnectionError` in engine |
| `513` | `WorkerTaskTimeoutError` | Translated `WorkerClientTimeoutException` in engine |

## RabbitMQ AMQP Analysis Transport

Implementation: `exaflow/controller/services/rabbitmq/`.

- **Optional locally, required in Helm:** `controller/config.toml` defaults
  `RABBITMQ_ENABLED="false"` (`RabbitMQSettings.from_config` ignores remaining
  fields when disabled). Helm `exaflow-controller.yaml` unconditionally sets
  `RABBITMQ_ENABLED="true"` and requires Secret `exaflow-rabbitmq` (`url`).
- **Dual connections (`consumer.py:AnalysisConsumer`):** Waits for
  `wla.initial_refresh_complete`. `connection` (`exaflow-analysis-consumer`)
  consumes (`prefetch_count = max_concurrent_experiments()`) and sends
  `ack`/`reject`; `publish_connection` (`exaflow-analysis-publisher`) opens an
  isolated per-attempt channel (`publisher_confirms=True`, `on_return_raises=True`)
  so broker memory/disk alarms never block acks. `_monitor_subscription` polls
  every `1s` for silent `Basic.Cancel` and closed publish connections.
- **Quorum queues & dead-lettering:** Durable quorum queues (`request_queue`,
  `dead_letter_queue`, `x-overflow: "reject-publish"`, `x-dead-letter-strategy:
  "at-least-once"`). Dead-letters (`reject(requeue=False)`) on missing
  `correlation_id`/`reply_to`, missing `reply_to` queue (passive declare checked
  **before** execution), or broker nack/mandatory return (`DeliveryError`).
- **Validation, dedup & `ReplyCache`:** Enforces `<= 16 MiB` (`request_too_large`),
  validates `correlation_id` (`RequestID`) and body/header ID match
  (`invalid_request`). Reuses in-flight `executions[request_id]` (`asyncio.shield`)
  or cached reply on `message.redelivered`. `ReplyCache` caps: **`300s` TTL**,
  **`128` entries**, **`64 MiB` total** (discarded on ack/reject; kept on ack
  failure). At-least-once delivery: logical `request_id` persists across
  retries; each attempt gets a new UUID `context_id`. On
  `ControllerShuttingDownError`, exits without ack/reject so broker requeues.
- **Replies & redaction:** `AnalysisReply` JSON (`succeeded`/`failed`, capped by
  `max_result_bytes = 16 MiB` -> `result_too_large`), persistent, `mandatory=True`,
  `timeout = publish_timeout` (`30s`). `error_summary` redacts `amqps?://\S+`;
  `/healthcheck/rabbitmq` `last_error` logs exception class name only.

## gRPC and Protobuf Contracts

Proto sources: `exaflow/protos/`.

Regenerate stubs from repo root:

```bash
uv run python -m grpc_tools.protoc -I . --python_out=. --grpc_python_out=. exaflow/protos/aggregation_server/aggregation_server.proto
uv run python -m grpc_tools.protoc -I . --python_out=. --grpc_python_out=. exaflow/protos/worker/worker.proto
```

### `WorkerService` (`exaflow/protos/worker/worker.proto`, `exaflow.worker.api`)

| RPC | Request | Response |
| --- | --- | --- |
| `GetWorkerInfo` | `1: request_id` | `1: WorkerInfo {1: id, 3: ip, 4: port, 5: data_folder, 6: auto_load_data}` |
| `ListDatasetsPerDataModel` | `1: request_id` | `1: repeated DatasetsInfoPerDataModel {data_model, repeated DatasetInfo {1: int32 code, 2: label, 3: repeated variables}}` |
| `GetDataModelCdes` | `1: request_id, 2: data_model` | `1: CommonDataElements {map<string, CommonDataElement {1: code, 2: label, 3: type, 4: DoubleValue min, 5: DoubleValue max, 6: repeated Enumeration {1: int32 code, 2: label}}>}` |
| `GetDataModelAttributes` | `1: request_id, 2: data_model` | `1: DataModelAttributes {1: repeated tags, 2: Struct properties}` |
| `Healthcheck` | `1: request_id, 2: bool check_db` | `1: bool ok` |
| `RunUdf` | `1: request_id, 2: udf_registry_key, 3: bytes kw_args (JSON), 4: bytes system_args (JSON)` | `1: bytes result (JSON), 2: result_format ("json-bytes-v1")` |

### `AggregationServer` (`exaflow/protos/aggregation_server/aggregation_server.proto`, `aggregation_server`)

`Status`: `STATUS_UNSPECIFIED=0`, `OK=1`, `ALREADY_CONFIGURED=2`, `NOT_FOUND=3`,
`MIN_WORKERS=4`, `TIMEOUT=5` (unused), `ERROR=6`.

| RPC | Request | Response |
| --- | --- | --- |
| `Configure` | `1: request_id, 2: int32 num_of_workers, 3: context_id` (+ `x-aggregation-owner`) | `1: Status, 2: status_message` |
| `Aggregate` | `1: request_id, 2: int32 step, 3: repeated Operation {1: aggregation_type, 3: bytes tensor}, 4: context_id` | `3: repeated bytes tensors` (Arrow IPC / UTF-8 JSON for `UNION`) |
| `Unregister` | `1: request_id, 2: context_id` | `1: Status, 2: status_message, 3: int32 remaining_workers` |
| `Cleanup` | `1: request_id, 2: context_id` (+ `x-aggregation-owner`) | `1: Status, 2: status_message` |

### Worker gRPC <-> Controller Status Mapping

| Worker Exception | Worker gRPC Status | Controller Exception (`worker_client/app.py`) | HTTP |
| --- | --- | --- | --- |
| `BadUserInput` | `INVALID_ARGUMENT` | `BadUserInput` | `460` |
| `InsufficientDataError` | `FAILED_PRECONDITION` | `InsufficientDataError` (skips worker) | `461` |
| `AnalysisExecutionError` | `ABORTED` | `AnalysisExecutionError` | `462` |
| Payload `> GRPC_MAX_MESSAGE_MB` | `RESOURCE_EXHAUSTED` | `WorkerMessageTooLargeError` | `413` |
| RPC deadline exceeded | `DEADLINE_EXCEEDED` | `WorkerClientTimeoutException` -> `WorkerTaskTimeoutError` | `513` |
| Other worker exception | `INTERNAL` | `RuntimeError("Analysis execution failed.")` | `500` |
| Shutdown cancellation | `FutureCancelledError` | `ControllerShuttingDownError` | `503` |
| Other transport error | Other `RpcError` | `WorkerClientConnectionError` -> `WorkerUnresponsiveError` | `512` |

`GRPC_MAX_MESSAGE_MB` (`exaflow/grpc_options.py`, default **`100` MiB**, `>= 1`)
sets both `max_send_message_length` and `max_receive_message_length` across all
3 services via their TOML configs.
