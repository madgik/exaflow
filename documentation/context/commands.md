# Commands

Command reference for Exaflow. For agent rules and algorithm workflow, start
with `AGENTS.md` at the repository root.

## Package Manager

Detected: uv for the root package and the nested `exadata-validator`
package.

Evidence:

- Root `pyproject.toml` and `uv.lock`.
- `exadata-validator/pyproject.toml` and `exadata-validator/uv.lock`.
- CI uses `astral-sh/setup-uv` and `uv sync --all-groups`.

## Install

Root package:

```bash
uv sync --all-groups
```

Optional shell:

```bash
source .venv/bin/activate
```

Optional hooks:

```bash
pre-commit install
```

Nested validator package:

```bash
cd exadata-validator
uv sync --all-groups
```

## Run Locally

Create local deployment config:

```bash
cp .deployment.sample.toml .deployment.toml
uv run inv create-configs
```

Deploy all local services:

```bash
uv run inv deploy
```

Deploy without installing dependencies:

```bash
uv run inv deploy --no-install-dep
```

Start services individually:

```bash
uv run inv start-controller
uv run inv start-worker --worker localworker1
uv run inv start-aggregation-server
```

Stop the controller. It gets SIGTERM, so Uvicorn drains running analyses and
runs its shutdown hooks, and `kill-controller` waits up to 195 s before it sends
SIGKILL. An idle controller exits at once. `--stop-timeout` (seconds) or the
environment variable `CONTROLLER_STOP_TIMEOUT` shortens the wait for every stop,
including the one `start-controller` and `cleanup` do first (10 s by default):

```bash
uv run inv kill-controller
uv run inv kill-controller --stop-timeout 5
```

Attach to service output:

```bash
uv run inv attach --controller
uv run inv attach --worker localworker1
```

Run an analysis request:

```bash
./run_analysis -a pca -y leftamygdala lefthippocampus -d PPMI_0 -m dementia:0.1
```

Dry-run an analysis request:

```bash
./run_analysis -a pca -y leftamygdala lefthippocampus -d PPMI_0 -m dementia:0.1 -n
```

### Local Flower

Use a trusted machine with synthetic data. The local cluster uses unauthenticated
loopback connections. Set `enabled = true` under `[flower]` in `.deployment.toml`
and run the following from the repository root.

```bash
uv run inv create-configs
uv run inv deploy
```

`create-configs` writes `configs/flower/coordinator.toml`, sets the controller
URL from `flower.coordinator.port` and gives each worker its own absolute
directory under `flower.scratch_root`. Relative paths start at the repository
root. Set `flower.cleanup_interval` to a positive number of whole seconds to
control each worker's expiry checks (default 60). Set `supernode_port` per worker or use the sequence starting at 8001.
All service ports must be unique. Regenerate configs after editing deployment
settings. Aggregation and Flower can be enabled independently.

`deploy` syncs the separate Python 3.12 environment when Flower is enabled.
It waits for SuperLink, a SuperNode per worker and the coordinator before
starting Exaflow. With `--no-install-dep`, sync both environments first.
For a standalone start or restart of just these Flower processes, run

```bash
uv sync --locked --project exaflow-flower
uv run inv start-flower
uv run inv kill-flower
```

Invoke launches each process directly from the Flower virtual environment.
Check `configs/flower/coordinator.log` and the service logs under
`configs/flower/runtime/`. Each process has a PID file beside its log.
`kill-flower` stops the coordinator, SuperNodes and SuperLink in that order.
It also stops nodes removed from the deployment file and leaves worker data intact.
`inv cleanup` also stops Flower as part of its existing data cleanup.
To disable Flower, stop it, set `enabled = false`, regenerate configs and
redeploy. See [coordinator settings](../../exaflow-flower/README.md#coordinator-settings).

## Controller Output Signing

The top-level controller setting `output_signing_key` reads `OUTPUT_SIGNING_KEY`
through the existing config template. Supply at least 32 cryptographically random
bytes encoded as standard Base64. For a local shell, generate a key without
printing its value:

```bash
set +x
export OUTPUT_SIGNING_KEY="$(uv run python -c 'import base64, secrets; print(base64.b64encode(secrets.token_bytes(32)).decode())')"
```

Load the same managed secret on subsequent starts, rather than rerunning this
command. All replicas must use the same key. If a custom controller config is
selected, regenerate it or add `output_signing_key = "${OUTPUT_SIGNING_KEY:-}"`
before the first TOML section. The config loader does not override older files
that lack this setting.

In Kubernetes the controller always references this externally provisioned Secret:

```yaml
output_signing:
  existing_secret: exaflow-output-signing
  signing_key_key: signing-key
```

The Secret entry contains the application's Base64 key text. The chart does not
generate the key or send it to workers. Its reference uses Kubernetes'
`optional: true`: a missing Secret or entry does not block controller startup.
The existing config default leaves the signing key empty; signing/replay then
fails closed while unrelated algorithms remain available. No unsigned fallback
is enabled. The production-test workflow provisions a separate test Secret.

A nonempty key is decoded and validated once during controller initialization,
then retained as masked `SecretBytes`. Invalid Base64 or fewer than 32 decoded
bytes prevent controller startup with a configuration error. An absent key is
allowed, but signing and replay cannot use an empty key.

Migration: replace the old `[kmeans_replay]` or `input_signing_key` setting and
`KMEANS_REPLAY_SIGNING_KEY` or `INPUT_SIGNING_KEY` with the top-level setting and
environment variable above; rename the Helm values to `output_signing`. There
are no legacy aliases. Existing Secrets can be referenced by their current name;
do not generate a different key merely to rename its reference.
Moving the same key preserves existing signed replay payloads. Changing the key
invalidates them. Restart controllers after a key change; no old-key fallback is
provided. Without a valid key, operations that sign or verify payloads fail closed.

Never commit or log the key. Base64 and `SecretBytes` masking are not encryption;
protect Secret storage, access and backups according to the
[Kubernetes Secrets guidance](https://kubernetes.io/docs/concepts/security/secrets-good-practices/).
Key compromise permits forged signatures, not direct decryption of patient data.
Signing does not replace authorization or cohort privacy checks.

## Build

Controller Docker image:

```bash
docker build -t <USERNAME>/exaflow_controller:<IMAGETAG> -f exaflow/controller/Dockerfile .
```

Worker Docker image:

```bash
docker build -t <USERNAME>/exaflow_worker:<IMAGETAG> -f exaflow/worker/Dockerfile .
```

Aggregation server Docker image:

```bash
docker build -f exaflow/aggregation_server/Dockerfile -t exaflow/aggregation_server:latest .
```

Nested validator package:

```bash
cd exadata-validator
uv build
```

## Test

Fast standalone suite:

```bash
uv run pytest -q tests/standalone_tests
```

CI standalone suite:

```bash
uv run pytest -q -n auto --dist worksteal --cov=exaflow --cov-report=xml:standalone_cov.xml tests/standalone_tests
```

For library-only checks, use the [library guide](../../exaflow/algorithms/fedloom/AGENTS.md#focused-checks).

Algorithm validation suite:

```bash
uv run inv create-configs
uv run inv deploy --no-install-dep
uv run pytest tests/algorithm_validation_tests/exareme3 --verbosity=4
```

Run the production suite serially against a RabbitMQ-enabled deployment with
`RABBITMQ_TEST_URL` supplied privately.

```bash
uv run pytest tests/prod_env_tests --verbosity=4
```

Nested validator tests:

```bash
cd exadata-validator
uv run pytest -q
```

## Lint / Format

CI and pre-commit run formatting and import-order checks. Agents must not run
Ruff manually; leave Ruff to the user's commit path or CI because its output is
noisy in agent sessions.

Pre-commit is available for humans and commit hooks, but agents should run it
only when explicitly asked.

## Typecheck

Unknown / TODO: verify. No mypy, pyright, or pyre configuration was detected in
the inspected repository files.

## Token / Output Discipline

Agents should keep command output scoped and quiet. Do not run these commands
without an explicit request or a concrete verification need:

- Ruff, formatters, or import sorters.
- Full verbose test suites such as `pytest -s`, `pytest -vv`, coverage runs, or
  prod environment tests.
- Broad log/template dumps such as `docker logs`, `kubectl logs`,
  `kubectl describe`, or unscoped `helm template`.
- Broad repo dumps such as `find .`, `tree`, `ls -R`, unscoped `rg --files`, or
  `cat` on large files.
- Unscoped `git diff`, `git show`, or `git log -p`.
- Dependency audit/outdated commands unless the task is about dependencies.

Prefer focused file reads, scoped searches, `--stat`, `-q`, and path-specific
test commands.

## Database / Migrations

No schema migration command was detected. Workers load CSV data into DuckDB.

Create DuckDB data for workers through Invoke:

```bash
uv run inv create-duckdb --worker localworker1
```

Structure test data paths:

```bash
uv run inv structure-data
```

## Kubernetes / Helm

Render chart:

```bash
helm template kubernetes/
```

Install chart:

```bash
helm install exaflow kubernetes/ --debug
```

Development kind setup is documented in `kubernetes/DevDeployment.md`.

## Algorithm Skill Commands

Scaffold/integrate a new algorithm:

```bash
uv run python .agents/skills/exaflow-algorithm-scaffold/scripts/integrate_new_algorithm.py --repo-root . --algorithm <algorithm_id> --family <family>
```

Re-run after implementation:

```bash
uv run python .agents/skills/exaflow-algorithm-scaffold/scripts/integrate_new_algorithm.py --repo-root . --algorithm <algorithm_id> --family <family> --skip-scaffold
```

Validate algorithm artifacts:

```bash
uv run python .agents/skills/exaflow-algorithm-validate/scripts/validate_algorithms.py --repo-root . --new-algorithm <algorithm_id>
```

## CI

- `.github/workflows/lint.yml` runs import-order lint and format checks.
- `.github/workflows/standalone_tests.yml` installs Python 3.11 and uv,
  then runs standalone tests.
- `.github/workflows/algorithm_validation_tests.yml` deploys local services and
  runs Exareme3 algorithm validation tests.
- `.github/workflows/prod_env_tests.yml` builds images, starts kind/Helm
  deployment, and runs prod environment tests.
- `.github/workflows/exadata_validator.yml` runs validator tests, builds the
  package, and smoke-tests the installed wheel.
- The dev, staging and release workflows each use a four-image build matrix for
  controller, worker, aggregation server and Flower. A failed image build leaves
  the remaining jobs running. See [image channels](../../kubernetes/README.md#image-channels).
- `.github/workflows/publish_exadata_validator.yml` publishes the validator
  package to its registry.
- `.github/workflows/ebrains.yml` runs the subset of validation tied to the
  EBRAINS integration path.
- `.github/workflows/docker-bake.hcl` defines the four targets built for the
  kind tests using the local registry.

## RabbitMQ

Set `rabbitmq.enabled=true` (Helm default) for broker intake or false for HTTP.
Broker intake requires a privately supplied `RABBITMQ_URL`. Configuration, Helm Secret
wiring, producer instructions, and test-broker provisioning are documented in
`documentation/rabbitmq-analysis.md`.

```bash
uv run pytest -q tests/standalone_tests/controller/rabbitmq
```

Fresh deployments use controller [workers] and workers_config.json; the Helm worker count is worker_count. Build fixtures with `uv run python tests/worker_data_paths_builder.py --workers localworker1 localworker2`. Test fixtures are assigned to the first listed worker.
