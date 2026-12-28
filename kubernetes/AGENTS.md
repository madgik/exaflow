# Agent Instructions: Kubernetes

Follow root [`AGENTS.md`](../AGENTS.md) first. This directory holds the
`exaflow` Helm v2 chart, values, templates, and cluster deployment docs. For
full Helm/env/probe tables, see
[`documentation/context/config-and-deployment.md`](../documentation/context/config-and-deployment.md).

## Commands

Render targeted templates (avoid unscoped `helm template` dumps unless needed)
and run the fast Helm/probe parity tests before reporting template changes done:

```bash
helm template exaflow kubernetes/ --show-only templates/exaflow-controller.yaml
helm template exaflow kubernetes/ --show-only templates/exaflow-localworker.yaml
helm template exaflow kubernetes/ --show-only templates/exaflow-aggregation-server.yaml

uv run pytest -q \
  tests/standalone_tests/controller/test_controller_probes.py \
  tests/standalone_tests/test_worker_probes.py \
  tests/standalone_tests/controller/rabbitmq/test_settings.py
```

Prod-like validation (only when Docker, kind, Helm, and local resources are
available):

```bash
uv run pytest -q tests/prod_env_tests
```

## Chart Invariants & Rules

- **Mandatory RabbitMQ Secret:** `templates/exaflow-controller.yaml`
  unconditionally sets `RABBITMQ_ENABLED="true"` and requires
  `rabbitmq.existing_secret` (`exaflow-rabbitmq`, key `url`, non-optional).
  Keep byte/millisecond env vars formatted with `int64` so Go templates never
  emit scientific notation.
- **Optional output signing Secret:** `output_signing.existing_secret`
  (`exaflow-output-signing`, key `signing-key`) stays `optional: true` and is
  never mounted on workers.
- **Shutdown grace parity:** Controller `terminationGracePeriodSeconds` equals
  `shutdown_prestop_delay (5) + graceful_timeout (120) + shutdown_rpc_cancel_timeout (5) + shutdown_cleanup_timeout (10) + shutdown_timeout (60) + shutdown_grace_margin (20) = 220s`,
  intentionally excluding `worker_tasks_timeout`. Keep `values.yaml` keys in
  sync with `exaflow/controller/services/controller_shutdown.py` (enforced by
  `test_controller_probes.py`).
- **Probe contracts:** Controller `startupProbe`/`livenessProbe` hit `/livez`
  (`5s` timeout); `readinessProbe` hits `/healthcheck` (timeout
  `worker_tasks_timeout`). Worker probes exec `python -m exaflow.worker.healthcheck`
  (`30s` timeout). Aggregation server uses native gRPC probes on `50051`.
- **Derived thread pools:** Worker `GRPC_MAX_WORKERS = max_concurrent_experiments + 4`;
  Aggregation Server `MAX_GRPC_CONNECTIONS = worker_count * max_concurrent_experiments`.
- **Node selectors (`managed_cluster: false`):** Controller and aggregation
  server select `master: "true"`; workers select `worker: "true"` (ignore older
  `nodeType=...` labels in `DevDeployment.md`).
- Treat image tags, ports, config mounts, volumes, secrets, and service wiring
  as human-review areas. Do not hardcode local paths or credentials.
- Update [`documentation/context/config-and-deployment.md`](../documentation/context/config-and-deployment.md)
  when Helm values, probes, or deployment contracts change.
