# Flower future work and open items

The [integration plan](plan.md) describes the implemented scope.
The [release checklist](#release-checklist) applies to each candidate.
The enhancements below can be scheduled independently.

## After the initial implementation

| ID | Work | Status / trigger | Questions to resolve when starting it |
| --- | --- | --- | --- |
| FW01 | Role-aware fit/transform preprocessing | Explicitly deferred by the user, C49/C50; separate [PRD](prd/role-aware-preprocessing.md) | Hook/specification contract, fitted-state representation, first supported step variants, and mapping local fitted state to validation-only workers |
| FW02 | Participant discovery | Revisit only if unrelated nodes cause failures in practice | Discovery currently queries every connected node and expects all replies. Training and evaluation require every selected participant for that role. Keep the requested worker set intact. |
| FW03 | Independent native/Flower eligibility | Deferred under C41 / R25; revisit if operational failures demonstrate the need | How to advertise each engine's availability without excluding healthy native execution or complicating discovery unnecessarily? |
| FW05 | Round/progress reporting | Excluded from the initial small coordinator under C25 | Required progress fields, source of truth, polling behavior, and whether partial rounds have useful user-facing meaning |
| FW06 | Pooled/global AUC across validation workers | Excluded by initial C45, which returns per-worker AUCs and pooled log loss | Choose and validate an evaluation method, accuracy, communication, and privacy requirements. Averaging local AUCs is not pooled AUC |

FW01 offers framework capabilities; the algorithm developer chooses the
statistical workflow. Independent evaluation fits on training datasets and
transforms **both training and validation** with that fitted state. The initial
integration does not add these phases or silently change existing preprocessing.

FW02 does not defer basic data/context/role isolation, required privacy checks, or
reporting the actual evaluation participants. FW03 keeps the current whole-pod
exclusion until there is a reason to change it. FW04 is implemented. Workers check
[prepared file expiry](design.md#prepared-files) even while idle.

## Longer-term work, not committed features

These were explicitly excluded from the initial scope. Reconsider each as a
separate product decision rather than assuming it will be implemented.

| Area | Existing decision | Needed before starting |
| --- | --- | --- |
| Persistent executions / restart recovery | C14 excludes it; C40 resets old work and permits RabbitMQ fresh-attempt redelivery | End-to-end controller persistence/ownership and reply delivery, coordinator/runtime state, and model checkpoints where training is to resume. Saving only SuperLink state is insufficient |
| Stored models and inference | C02 returns metrics only | Model ownership, storage/access/lifetime, inference input/output contracts, and disclosure review |
| Random train/validation row splitting and cross-validation | C06 uses separate whole datasets | Explicit splitting unit, reproducibility, privacy after each split, and fit/transform behavior within each fold; do not assume dataset-code separation proves distinct patients |

## Release checklist

- **Maintainers** run the [two Python suites and integration checks](../context/testing.md#flower)
  and confirm the candidate passes the RabbitMQ kind production environment suite.
  Verify the XGBoost reference counts, per-worker AUCs and pooled log loss.
- **Operators** test queue saturation alongside native work, startup reset,
  worker readiness recovery, expired file removal and rollback with Flower disabled.
  Verify that the cluster enforces the [deployment restrictions](../../kubernetes/README.md#flower).
- **Privacy reviewer** reviews shared model updates, counts, metrics and XGBoost
  settings on the target deployment. Record approval before releasing. Minimum
  row counts alone cannot establish that a shared model is safe to disclose.
- **Release owner** verifies that the release workflows published all four
  matching image tags to Docker Hub and Harbor before upgrading. Drain analyses,
  deploy the matching chart and images together, and verify both execution paths.

## Closed choices, not a future-work queue

Do not revive cross-version compatibility, specification hashes, coordinator gRPC,
legacy request/result aliases, Flower-side duplicate privacy checks, or an extra
reverse proxy as prerequisites. They were deliberately excluded. The prerequisite work is complete.

Flower currently requires complete data. A future fit/transform extension must
keep validation rows out of training-time parameter estimation.
