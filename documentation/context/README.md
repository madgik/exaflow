# Repository Context

This directory contains durable context for humans and AI coding agents working
on Exaflow.

## Files

- `architecture.md`: system design, runtime flow, and boundaries.
- `module-index.md`: directory/module ownership and navigation notes.
- `commands.md`: install, run, build, test, lint, format, and deployment
  commands.
- `testing.md`: testing strategy and validation matrix.
- `conventions.md`: coding patterns and repository norms.
- `risk-register.md`: fragile, security-sensitive, or high-review areas.
- `decision-log.md`: lightweight architectural decision log.
- `code-review-checklist.md`: human and AI review checklist.
- `ai-task-templates.md`: reusable prompts for common agent tasks.

Library-specific development context is maintained in the
[Fedloom development guide](../../exaflow/algorithms/fedloom/AGENTS.md), alongside its implementation.
This directory owns application architecture, integration, and operational context.

## Related Proposals

- [Flower integration refactor](../flower/plan.md): living implementation plan,
  [design](../flower/design.md), and [decision log](../flower/decisions.md).
  Deferred features and remaining open items live in the
  [follow-up register](../flower/future-work.md), with a separate
  [future preprocessing PRD](../flower/prd/role-aware-preprocessing.md).
  [Flower](../../exaflow-flower/README.md) has its own Python 3.12 environment,
  lockfile and installed algorithm registry. The controller integrates over
  HTTP and workers export private Arrow files.

## How To Use This Context

Start with `AGENTS.md` at the repository root, then open the context file that
matches the task. `AGENTS.md` holds non-negotiable rules and algorithm workflow;
this directory holds detailed reference material (commands, architecture,
testing matrix, risks). For algorithm work, also read
`documentation/new-algorithm-setup.md` and use the skills under
`.agents/skills/`.

Keep these files current when commands, architecture, risks, or conventions
change. Mark uncertain information as `Unknown / TODO: verify` instead of
guessing.
