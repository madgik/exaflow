# Exaflow LLM Wiki (`documentation/context/`)

Source-verified reference for agents and reviewers. Use the single task router
in [`AGENTS.md`](../../AGENTS.md#wiki-task-router) to open only the matching
`#section` and stop reading once your question is answered.

## Ownership & Maintenance

- **Always-loaded rules & single router:** [`AGENTS.md`](../../AGENTS.md)
- **LLM wiki (this directory):** `architecture.md`, `repo-map.md`,
  `data-types-and-filters.md`, `api-and-transports.md`,
  `worker-and-aggregation.md`, `algorithms-catalog.md`,
  `algorithms-contracts.md`, `config-and-deployment.md`,
  `testing-and-validation.md`, `security-privacy-and-risks.md`,
  `gotchas-and-invariants.md`
- **Subtree guides:** `exaflow/algorithms/fedloom/AGENTS.md`,
  `exaflow/algorithms/exareme3/README.md`, `kubernetes/AGENTS.md`,
  `exadata-validator/AGENTS.md`, `exaflow/protos/README.md`
- **Skills:** `.agents/skills/exaflow-algorithm-{scaffold,validate}/`
- **Human docs:** `documentation/{api-specification,rabbitmq-analysis,new-algorithm-setup}.md`,
  `documentation/algorithms/*.md`, `exaflow/algorithms/fedloom/docs/*.md`

Maintenance rules:

1. **Edit in place; never append history.** Keep one canonical owner per fact.
1. **Verify against source.** Mark uncertain items `Unknown / TODO: verify`.
1. **Preserve external anchors:** `AGENTS.md#preprocessing-minimum-row-checks`,
   `algorithms-contracts.md#application-error-translation`,
   `config-and-deployment.md#controller-output-signing-output_signing_key`,
   `exaflow/algorithms/fedloom/AGENTS.md#{exceptions-and-diagnostics,architecture-and-interfaces,method-documentation,focused-checks}`,
   `exaflow/algorithms/exareme3/README.md#domain-layout`.
