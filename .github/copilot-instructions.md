# GitHub Copilot Repository Instructions

Follow [`AGENTS.md`](../AGENTS.md) for all repository rules, essential commands,
and the single task router into `documentation/context/`. Open only the routed
`#section` or file for your task and stop reading once answered.

Subtree guides (load only when working in that subtree):

- [`exaflow/algorithms/fedloom/AGENTS.md`](../exaflow/algorithms/fedloom/AGENTS.md)
- [`exaflow/algorithms/exareme3/README.md`](../exaflow/algorithms/exareme3/README.md)
- [`kubernetes/AGENTS.md`](../kubernetes/AGENTS.md)
- [`exadata-validator/AGENTS.md`](../exadata-validator/AGENTS.md)

For every change: keep diffs minimal, do not run Ruff manually, run focused
tests first, avoid backwards-compatibility shims unless requested, and report
risks and verification commands.
