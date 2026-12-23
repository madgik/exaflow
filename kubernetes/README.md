# Exaflow devops with Kubernetes

- [Cluster installation with microk8s.](docs/ClusterInstallWithMicrok8s.md)
- Cluster installation with kubeadm. TODO: add docs/ClusterInstallWithKubeadm.md
- [Exaflow deployment with helm.](docs/ExaflowDeployment.md)

## Flower

Flower defaults to disabled. Before enabling it, provision a single Secret
named by `flower.tls_secret` (default `exaflow-flower-tls`) in the release
namespace. Include `tls.crt`, `tls.key` and `ca.crt`. Issue the server certificate
with DNS SAN `exaflow-flower` and IP SAN `127.0.0.1`. Only SuperLink mounts
the server private key. The coordinator and SuperNodes mount just `ca.crt`.
Keep the CA private key outside the cluster.

Use a dedicated cluster with trusted workloads.
[Automatic SuperNode authentication](https://flower.ai/docs/framework/how-to-authenticate-supernodes.html)
verifies message signatures. Any SuperNode that can reach the listener can join.
Workers can scale without provisioning keys. Drain work and replace the Flower
and worker pods when rotating the certificate. CI creates a one-day certificate
for disposable clusters only.

Use a cluster that enforces [NetworkPolicies](https://kubernetes.io/docs/concepts/services-networking/network-policies/).
The coordinator HTTP port accepts controller traffic. The SuperLink TLS port
accepts local worker pods. The CLI connects over loopback. Keep the service
internal and restrict who can assign these pod labels. Permitted pods are
trusted with SuperLink's shared listener, including app submission routes.
Model disclosure requires human privacy review before production rollout.

### Image channels

The coordinator, SuperLink and SuperNodes use the same `exaflow_flower` image.
Build it from the repository root with `exaflow-flower/Dockerfile`. Use the same
source revision for the controller, worker, aggregation server and Flower images.

| Trigger | Flower image |
| --- | --- |
| Push to `master` | `madgik/exaflow_flower:dev` |
| Staging build | `madgik/exaflow_flower:<branch>` and `madgik/exaflow_flower:<branch>-<commit>` |
| Published release | Matching release tags under `madgik/exaflow_flower` and `docker-registry.ebrains.eu/medical-informatics-platform/exaflow_flower` |

### Rollout and verification

Verify all four image tags exist in the selected registry. Set
`exaflow_images.repository` to the registry and namespace, and
`exaflow_images.version` to the shared tag. An explicit `exaflow_images.flower_tag`
overrides the shared tag for all three Flower containers.
The RabbitMQ kind values enable Flower in the existing deployment.
Drain active analyses and deploy the controller, coordinator and workers together.
The controller and coordinator must agree on the private execution headers.
Flower requires the [PrepareFlower RPC](../exaflow/protos/README.md#flower-preparation)
on every selected worker.

Enabling Flower adds one coordinator and SuperLink pod behind the internal
`exaflow-flower` service (HTTP 8080 and Flower 8000). Each worker adds a
SuperNode and shares a private `emptyDir` with it, limited by
`flower.scratch_size_limit` (1 GiB). Only the worker mounts CSVs and DuckDB.
`flower.max_concurrent_runs` sets both RabbitMQ prefetch and the coordinator's
live execution limit (default 1). Pending submissions and unconfirmed stops
occupy slots. Excess starts fail with `flower_capacity_exceeded`.
`flower.resources` applies to each Flower container. Each requests 100m CPU
and 256 MiB with limits of 2 CPUs and 2 GiB by default. Allow additional
capacity for the worker itself. The controller and coordinator use Recreate
rollouts. A failed reset keeps the Flower subscription stopped. Check
`/healthcheck/rabbitmq` and the coordinator logs. A capacity reservation warning
after an ambiguous submission or stop means the run may still be live.
Restore SuperLink connectivity and restart the coordinator to drain unfinished
runs before readiness. Restart the controller if its startup reset failed.
Verify `/readyz` on the coordinator and Flower consumption on the controller
before sending new work. Check that the selected workers appear in dataset
discovery. A failed SuperNode readiness probe can exclude the whole worker pod
from native and Flower analyses. Check its CA mount, SuperLink address, network
policy and pod readiness before refreshing the worker landscape.

A restart discards partial models. Existing queued requests remain in RabbitMQ.
`flower.timeout` sets the analysis deadline in seconds (default 600).
`flower.algorithm_folders` sets the controller's `FLOWER_ALGORITHM_FOLDERS`
when Flower is enabled. Leave it empty to use bundled specifications. A
comma-separated list replaces the default. Each path must already be readable
inside the controller container. See [Flower discovery](../exaflow/controller/README.md#flower-algorithm-discovery).

Set `flower.coordinator.port`, `flower.superlink.port` and `flower.supernode_port`
to change the default ports (8080, 8000 and 8001). Service addresses and probes
follow those values. `flower.scratch_root` sets the shared mount path on both
containers (default `/opt/flower-data`). Workers check for expired exports at
startup, before each export and every `flower.cleanup_interval` seconds (positive
integer, default 60). This controls the sweep frequency. The manifest deadline
controls expiry. If cleanup fails, check worker logs and scratch permissions.
The worker retries at the next interval. Under `flower.coordinator`, the
`poll_interval`, `retention` and `message_timeout` values use seconds, as does
`flower.superlink.cli_timeout`. See [coordinator settings](../exaflow-flower/README.md#coordinator-settings).

### Rollback

Drain active jobs and upgrade with `flower.enabled=false`.
The worker rollout removes ephemeral inputs and sidecars. Restore the matching
chart, images and credentials together when reverting versions. No database or
protobuf migration is needed. Leave broker queues intact.
