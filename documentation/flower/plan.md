# Flower integration plan

The integration is implemented through step 4. Step 5 covers release verification,
publication and deployment. Flower is opt-in. The [release checklist](future-work.md#release-checklist)
includes the required privacy review before rollout.

The [local integration test](../../tests/flower_integration_tests/test_local_execution.py)
runs XGBoost and a test-only distributed mean. The RabbitMQ kind suite checks
[XGBoost metrics](../../tests/prod_env_tests/test_xgboost.py) across two workers.
See [testing instructions](../context/testing.md#flower) for both environments.

| File | Read it for |
| --- | --- |
| [plan.md](plan.md) (this file) | One-page overview, scope, and the order of work |
| [design.md](design.md) | How each part works, with diagrams |
| [decisions.md](decisions.md) | Confirmed choices and implementation recommendations |
| [failure-board.md](failure-board.md) | Failure stages, detection, notification, replies, and restart cleanup |
| [future-work.md](future-work.md) | Deferred enhancements and open initial-release details |
| [Role-aware preprocessing PRD](prd/role-aware-preprocessing.md) | Future fit/transform capabilities, responsibilities, and acceptance requirements |

## Overview

**Goal:** run federated XGBoost (binary classification) with Flower through the
normal Exaflow analysis flow, and return per-worker AUCs and pooled log loss.
The outcome has exactly two categories. No model is stored or returned to the user.

```mermaid
flowchart LR
    user(["User"]) -->|"RabbitMQ"| ctrl

    subgraph central["Central site"]
        ctrl["Exaflow controller"]
        subgraph fpod["Flower coordinator pod"]
            coord["Coordinator"]
            slink["SuperLink"]
        end
    end

    subgraph ha["Hospital A worker pod"]
        wa["Exaflow worker"] -->|"writes"| sa[("Prepared files")]
        sa -->|"reads"| fa["Flower sidecar"]
    end

    subgraph hb["Hospital B worker pod"]
        wb["Exaflow worker"] -->|"writes"| sb[("Prepared files")]
        sb -->|"reads"| fb["Flower sidecar"]
    end

    ctrl -->|"1. PrepareFlower"| wa
    ctrl -->|"1. PrepareFlower"| wb
    ctrl -->|"2. start run, get result"| coord
    coord --> slink
    fa <-->|"3. model and trees"| slink
    fb <-->|"3. model and trees"| slink
```

### How one analysis runs

1. A user starts an XGBoost analysis. The request arrives on the RabbitMQ intake
   queue. The controller routes it to the Flower queue. The Flower consumer and
   coordinator both enforce `flower.max_concurrent_runs` (default 1).
1. The controller asks every worker that holds a requested dataset to prepare its
   data. Each worker applies filters and the optional Missing Values Handler
   separately to training and validation data. Each role must pass the privacy
   minimum before the worker publishes Arrow files in its private directory.
1. The controller asks the Flower coordinator to start a training run.
1. Flower's server (SuperLink) sends the current model to the Flower sidecar at
   each training hospital. Each sidecar reads its local files, trains, and sends
   back new trees. This repeats for a fixed number of rounds.
1. The hospitals holding validation data score the final model.
1. The coordinator passes per-worker AUCs and pooled log loss to the controller,
   which replies to the user. The sidecars delete the prepared files.

### What is new, what changes, what stays

| | Items |
| --- | --- |
| **New** | `exaflow-flower/` project and image; Flower coordinator pod (coordinator and SuperLink); Flower sidecar and scratch volume in each worker pod; the `PrepareFlower` worker RPC |
| **Changes** | New `FlowerStrategy` in the controller; Helm chart; Flower specifications loaded from copied JSON; XGBoost result fields |
| **Completed on master** | Legacy Flower runtime and global-worker role removed; common dataset catalog and disjoint training/validation selection; RabbitMQ required by Helm; native statistical library renamed to Fedloom |
| **Changes first ([prerequisites](#prerequisites))** | One intake mode per deployment; router and two executor queues; limits from queue prefetch; one `Exareme3Strategy` |
| **Stays** | Native algorithms and their results; current explicit preprocessing contract; privacy thresholds; native `RunUdf` RPC; aggregation server; current analysis request/reply format |

## Scope

In scope:

- Binary XGBoost as the first production algorithm.
- Exactly two outcome categories, with an explicit positive class. Return
  per-worker AUCs and log loss pooled by evaluation row count.
- Separate whole datasets for training and validation. Validation may span multiple
  workers, including workers that also train.
- Exaflow and Flower images released together as one product version.
- Require complete inputs and check privacy separately for each assigned role
  before publishing Arrow files.
- Private SuperLink access with NetworkPolicies/TLS, trusting permitted workloads
  and operators. Exaflow submissions use the coordinator's local CLI; there is no
  extra reverse proxy or enforced coordinator-only Control API access (C29/C39).

Out of scope:

- Role-aware fitted preprocessing and training-only fit/state replay (C49/C50),
  tracked in its [future PRD](prd/role-aware-preprocessing.md).
- Storing models, inference, or a public job API.
- Saving execution state or recovering runs after a restart
  ([background](design.md#appendix-what-restart-recovery-would-need)).
- Compatibility between different Exaflow and Flower versions.
- Random row splits between training and validation.

## Prerequisites

P1 landed on master. P2 and P3 are implemented on this branch.
P2 routes by enabled specification type. Enabling Flower adds XGBoost to the catalog.

| Step | Status | Change | Why Flower needs it | Details |
| --- | --- | --- | --- | --- |
| P1 | Complete | Global-worker removal (`829b2888`) and legacy Flower retirement (`756c61be`) | Any worker can hold validation datasets | [Implemented baseline](design.md#prerequisite-global-worker-removal) |
| P2 | Implemented on branch | One intake mode per deployment (`rabbitmq` or `http`), a router, and separate `exareme3` and `flower` queues; queue prefetch replaces shared admission | Separate native and Flower admission limits | [Intake and queues](design.md#prerequisite-analysis-intake-and-queues) |
| P3 | Implemented on branch | Merge the two Exareme3 strategies into one, with a shared `aggregation_context` helper | Native aggregation stays independent of Flower preparation | [One Exareme3 strategy](design.md#prerequisite-one-exareme3-strategy) |

## Order of work

Each step ends with something that runs.

```mermaid
flowchart LR
    pa["P1. Complete on master<br/>global worker removed"] --> p1["1. Flower alone<br/>XGBoost on a laptop"]
    pb["P2. Intake mode<br/>and queues"] --> p1
    pc["P3. One Exareme3<br/>strategy"] --> p1
    p1 --> p2["2. Thin end to end<br/>two workers, no preprocessing"]
    p2 --> apps["2.5. Installed algorithm dispatch"]
    apps --> p3["3. Data correctness<br/>filters, roles, privacy"]
    p3 --> p4["4. Hardening<br/>security, cleanup, limits"]
    p4 --> p5["5. Release<br/>prod tests, docs, images"]
```

| Step | Status | Outcome |
| --- | --- | --- |
| 1. Standalone | Implemented | [Flower project](../../exaflow-flower/README.md) with CPU XGBoost and a two-worker reference test |
| 2. End to end | Implemented | Controller scheduling, dedicated `PrepareFlower` RPC, private Arrow files and coordinator execution |
| 2.5. Algorithm dispatch | Implemented | Installed [algorithm registry](../../exaflow-flower/README.md#adding-an-algorithm), JSON specifications and shared app entrypoints |
| 3. Data correctness | Implemented | Dataset codes, role-specific preprocessing, category order and per-role privacy checks |
| 4. Hardening | Implemented | Attempt IDs, capacity limits, cancellation, restart cleanup, periodic expiry checks, TLS and restricted ingress |
| 5. Release | Verification required | Validate the candidate in kind, obtain approval and publish matching controller, worker, aggregation server and Flower images |

## Acceptance checks

- Native algorithms keep their results and preprocessing behavior.
- XGBoost allows only role-local missing-value handling. Verify filters and integer dataset codes
  against the shared DuckDB loader.
- Training and validation inputs stay separate even when one worker holds both.
- Every assigned worker/role meets the existing privacy minimum independently.
  Insufficient training or validation input fails the whole requested analysis;
  users can explicitly rerun with a different dataset selection.
- Single-worker XGBoost matches a deterministic reference. Multi-worker bagging is
  compared with Flower's own method, not with pooled data.
- Concurrent runs, duplicate submissions, failures, timeouts, restarts, and
  cancellation never mix inputs or return stale results. Every selected
  worker must respond in its assigned rounds. C44 defers changes to discovery.
- Only transient HTTP execution-status reads may retry within a bounded budget
  and the execution deadline. Exhausted status reads, failed start/cancel/reset/CLI
  operations, failed forwarding, run failures, and detected execution loss produce
  terminal errors without analysis resubmission or recovery.
- XGBoost requires an outcome declared as `binary`. Every
  worker uses the same positive-class mapping. Results contain per-worker AUCs and
  row-weighted pooled log loss, with no combined AUC field.
- Controller and worker images do not install Flower or XGBoost. The controller
  reads Flower specifications without importing the Flower project.
- The coordinator accepts only enabled IDs from its installed app catalog and
  rejects external bundles, paths, URLs, or entrypoint overrides. This does not
  claim that Flower itself prevents direct submission of another app bundle.
- If either worker container is unready/unhealthy, exclude that pod from analyses.
  Re-admit it after readiness recovers; use normal ready-only discovery.
- Only allowed pods reach SuperLink, with no extra proxy. Application submissions
  use the coordinator; allowed worker pods are trusted with the shared listener.
  SuperNodes use TLS and automatic authentication in a trusted cluster under C29.
- Helm renders with Flower enabled and disabled.
- Queued Flower requests do not consume native executor slots. Verify shared-router
  overflow behavior and restart admission before claiming latency isolation or a
  hard `flower.max_concurrent_runs` bound through failures.
- Preserve publisher connection isolation, request ID validation, active duplicate
  handling, retained replies, and bounded cancellation/cleanup across consumer
  reconnects and controller shutdown.
- In `rabbitmq` mode, `POST /analysis` is refused and the specification and
  metadata endpoints still work.
- Controller AMQP setup declares the analysis/dead-letter queues before consumers
  start; producers provision their reply queues before submitting requests. See
  [queue ownership](design.md#queue-creation-and-ownership).
- The router selects the executor queue by algorithm type. With Flower disabled,
  `xgboost` receives the standard unknown-algorithm error.
- After controller restart, the Flower consumer starts only after the idempotent
  reset has stopped/cleaned old owned runs. AMQP redelivery then starts fresh attempts.
- Normal controller/coordinator upgrades use `Recreate`; excess coordinator starts
  return `flower_capacity_exceeded` without retry. Verify the notification and
  settlement paths on the [failure-flow board](failure-board.md).

The [follow-up register](future-work.md) lists deferred features and the remaining
initial implementation/release decisions, with owners. The
[decision log](decisions.md) remains the source of confirmed choices. In
particular, C49/C50's future PRD, C44's enhanced participation policy, and C41's
possible independent-eligibility enhancement do not enlarge the initial scope.

## Risks and rollback

- **Model privacy.** XGBoost trees contain values derived from patient data, and
  every hospital receives the combined model. See
  [XGBoost and privacy](design.md#xgboost-and-privacy). This needs a privacy
  sign-off before release.
- **Preprocessing.** Flower requires complete data. The separate future PRD
  addresses fitting transformations on training rows only.
- **Shared pods.** The sidecar shares CPU, memory, and disk with the worker.
  Resource limits and the readiness rule in
  [Inside a worker pod](design.md#inside-a-worker-pod) contain this.
- **Rollback.** Drain analyses and set `flower.enabled=false` in Helm. Check
  native discovery and run a native analysis after the worker rollout.
  See the [deployment guide](../../kubernetes/README.md#flower).
