# Agent Handoff

Chinese counterpart: [AGENTS.zh-CN.md](AGENTS.zh-CN.md). This file is authoritative; change both together.

Read before making changes:

1. `docs/handoff.md` — repository state, setup, the development workflow
2. `skills/cuda-samples-v12.9-rocm10/SKILL.md` — mechanisms, commands, failure signatures
3. `skills/cuda-samples-v12.9-rocm10/references/known-issues.md` — measured problems and candidate adaptations

## Fixed decisions

```text
Target ROCm:           10.0.0
CUDA Toolkit baseline: 12.9
CUDA Samples:          v12.9
Samples commit:        cab7c66b4fcf35b09ea8fbc4c3c1a9272e92d997
Primary deliverable:   skills
```

## Scope of this repository

Pre-HIPIFY include redirect, the `rocm10_compat` overlay and exactly one
post-HIPIFY rule (`HIP-PTX-INTRINSIC-001`), plus the conversion/verification
tooling and 22 sample specs. Further adaptations are added through the workflow
in `docs/handoff.md` §4; candidates live in `known-issues.md`.

## Non-negotiable constraints

- Use CUDA Samples v12.9 only; ROCm 10.0.0 as target.
- No patch files as the migration mechanism; no AI model in the execution path.
- Do not modify the original cuda-samples checkout.
- Do not lower C1/C2/C3 to make a sample pass; do not claim support beyond
  recorded evidence (`docs/evidence/baseline.md`).
- Do not introduce v13.5 samples. Keep generated artifacts out of Git.
- Keep every `*.zh-CN.md` (README, AGENTS, SKILL, handoff, known-issues) in sync with their English originals.
- **Every adaptation fix must be written into the skill in the same commit**
  (SKILL.md tables + a `known-issues.md` entry + the evidence file). See
  `docs/handoff.md` §4.

## Commands

```bash
make test        # no GPU needed, must be green
make lint
make verify      # pinned checkout check
make env         # target machine only
make run-specs   # target machine only
```
