## gRPC stub generation

From the repository root, regenerate the Python stubs with:

Aggregation server:

```bash
uv run python -m grpc_tools.protoc \
  -I . \
  --python_out=. \
  --grpc_python_out=. \
  exaflow/protos/aggregation_server/aggregation_server.proto
```

Worker service:

```bash
uv run python -m grpc_tools.protoc \
  -I . \
  --python_out=. \
  --grpc_python_out=. \
  exaflow/protos/worker/worker.proto
```

Stage the regenerated files with the schema changes so the commit hooks apply
the repository's import ordering and formatting.

## Execution context compatibility

Aggregation RPCs carry `request_id` for logical request tracing and a required
`context_id` for the execution attempt. Configure, Aggregate, Unregister, Cleanup,
and cancellation tombstones use `context_id` as their state key. UDF system
arguments carry the same context to every worker; logs retain the request ID.
Controller, workers, and aggregation server must be upgraded together. Older
clients that omit the context are rejected; there is no request-ID fallback.
Ownership-token checks on Cleanup remain mandatory.

## Worker schema compatibility (integer CDE codes)

The worker schema carries categorical codes and dataset codes as integers with
no backwards-compatibility shims. Controller and workers must be upgraded
together; mixed versions fail loudly instead of degrading:

- `DatasetInfo.code` is `int32` on the original tag. Old `string` payloads are
  wire-incompatible and fail to parse.
- `CommonDataElement.enumerations` is `repeated Enumeration {int32 code, string label}` on tag 9. The old `map<string, string>` (tag 5) and
  `enumerations_order` (tag 8) are reserved and retired; the repeated field
  preserves the declared level order natively.
- `RunUdfRequest.kw_args` and `system_args` are JSON-encoded `bytes` on the
  original tags (tags 3 and 4, same length-delimited wire type). Old `Struct`
  payloads fail JSON parsing on the worker. JSON bytes keep integer values
  exact (no float widening) and preserve dict key order.
- `DataModelAttributes.properties` still uses `google.protobuf.Struct`; it
  carries descriptive string/list attributes only.

## Flower preparation

`PrepareFlowerRequest` carries a request ID and the JSON bytes of one
`FlowerPreparation`. It includes the context ID, expiry, algorithm, preprocessing steps, source and final CDEs,
filters and worker-local integer dataset codes for each role. The response
contains only the worker ID and prepared roles. Files and row counts stay local
during preparation.

This adds a worker RPC and leaves the native `RunUdf` wire contract unchanged.
An older worker returns `UNIMPLEMENTED` for `PrepareFlower`. Drain analyses and
upgrade or roll back controller and worker images together before resuming Flower.
