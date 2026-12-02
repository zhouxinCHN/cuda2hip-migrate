# ROCm 10.0.0 CUDA Samples v12.9 Migration Toolchain

Toolchain for migrating **CUDA Samples v12.9** to **ROCm 10.0.0**
with HIPIFY plus a minimal, deterministic adaptation layer. No patch files, no
model in the execution path.

| Item | Value |
|---|---|
| Target ROCm | `10.0.0` |
| CUDA Toolkit baseline | `12.9` |
| CUDA Samples | `v12.9` @ `cab7c66b4fcf35b09ea8fbc4c3c1a9272e92d997` |
| Primary deliverable | Skills (`skills/cuda-samples-v12.9-rocm10/`) |

中文版:[README.zh-CN.md](README.zh-CN.md)(英文版为准,两份同步修改)。

## What is in here

- Pre-HIPIFY include redirect (`helper_cuda.h`, `helper_cuda_drvapi.h` → overlay).
- The `rocm10_compat` overlay headers.
- One post-HIPIFY rule: `HIP-PTX-INTRINSIC-001`.
- hipify-clang runner, shared conversion core, `convert` (project level),
  `verify` (single `.cu`), sample runner with C1/C2/C3 evidence.
- Manifest of all 188 v12.9 samples and 22 sample specs.

There is no support claim for the 188 samples beyond recorded evidence. The
only recorded evidence is `docs/evidence/baseline.md`: 22 specs, all reaching
C3 on ROCm 10.0.0 / `gfx1201` in Docker.

## Start here

1. [`docs/handoff.md`](docs/handoff.md) — state, setup, development workflow
2. [`skills/cuda-samples-v12.9-rocm10/SKILL.md`](skills/cuda-samples-v12.9-rocm10/SKILL.md)
3. [`skills/cuda-samples-v12.9-rocm10/references/known-issues.md`](skills/cuda-samples-v12.9-rocm10/references/known-issues.md)

Adaptation fixes are written into the skill; see handoff §4.

## Quick start

```bash
make test                       # no GPU needed
./scripts/fetch_cuda_samples.sh # pinned checkout into third-party/ (git-ignored)
make verify
```

On the ROCm 10.0.0 target machine:

```bash
make env
make run-specs                  # artifacts/<sample>/evidence.json
```

### Project conversion (developer preview)

```bash
PYTHONPATH=src python3 -m rocm10_samples_compat convert \
  --input ./cuda-app --output ../cuda-app-hip --cuda-root /usr/local/cuda-12.9
```

Source conversion only; it does not build or run. See
[`docs/generic-conversion.md`](docs/generic-conversion.md).

### Standalone source verification

```bash
PYTHONPATH=src python3 -m rocm10_samples_compat verify \
  --input ./test.cu --output ./artifacts/verify --expect-stdout "PASS"
```

Exit 0 `passed`, 1 `failed`, 2 `blocked`. Standalone cases report
`verification_strength` (`verified`, `exit-status-only`, `build-only`), not
C1/C2/C3.

## CLI

```text
check-env [--json] [--strict]
convert --input DIR --output DIR [--cuda-root DIR] [--compile-commands FILE | --no-configure] ...
show-manifest | list-batches | list-samples --batch B | list-specs
verify-checkout [--checkout DIR]
verify --input FILE.cu [--output DIR] [--arch gfxNNNN] [--expect-exit N] [--expect-stdout T] ...
run-sample --sample NAME [--artifacts DIR] [--arch gfxNNNN]
run-batch --batch B [--artifacts DIR] [--arch gfxNNNN]
```

Entry point: `rocm-cuda-migrate` (also `python3 -m rocm10_samples_compat`).
