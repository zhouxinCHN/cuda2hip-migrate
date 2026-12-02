# Handoff

Chinese counterpart: [handoff.zh-CN.md](handoff.zh-CN.md). This file is authoritative; change both together.

Read this, then `skills/cuda-samples-v12.9-rocm10/SKILL.md`. Together they are
everything needed to develop in this repository.

## 1. What this repository is

A toolchain that migrates CUDA Samples v12.9 to ROCm 10.0.0 with HIPIFY plus a
small deterministic adaptation layer: no patch files, no model in the execution
path. Components:

| Component | Where |
|---|---|
| Pre-HIPIFY include redirect (`helper_cuda.h`, `helper_cuda_drvapi.h` → overlay) | `redirects.py` |
| Compatibility overlay headers | `overlay/rocm10_compat/` |
| Post-HIPIFY rule `HIP-PTX-INTRINSIC-001` | `rules/ptx_intrinsics.py` |
| hipify-clang runner, conversion core, `convert`, `verify`, sample runner (C1/C2/C3) | `hipify.py`, `conversion.py`, `project.py`, `verify.py`, `pipeline.py` |
| Manifest of all 188 samples, 22 sample specs | `data/` |

Adaptation problems that are not yet solved are catalogued, with failure
signatures and candidate mechanisms, in
`skills/cuda-samples-v12.9-rocm10/references/known-issues.md`.

## 2. Fixed decisions

```text
Target ROCm:           10.0.0
CUDA Toolkit baseline: 12.9
CUDA Samples:          v12.9  (commit cab7c66b4fcf35b09ea8fbc4c3c1a9272e92d997)
Primary deliverable:   skills (SKILL.md + references/) backed by deterministic code
```

Constraints (unchanged): no v13.5 samples; no patch files; no model at run time;
never modify the cuda-samples checkout; never lower C1/C2/C3 to pass; never
claim support beyond recorded evidence; generated artifacts stay out of Git.

## 3. Setup

```bash
./scripts/fetch_cuda_samples.sh     # pinned checkout into third-party/ (git-ignored)
make test                           # no GPU needed; must be green
make lint                           # ruff
make verify                         # checkout is pristine and pinned
```

Target machine only (ROCm 10.0.0, hipify-clang, hipcc, CUDA 12.9 headers at
`/usr/local/cuda-12.9`, a `gfx` GPU):

```bash
make env                            # strict environment check
make run-specs                      # every sample that has a spec
python3 -m rocm10_samples_compat run-sample --sample vectorAdd
```

Use `run-specs` (or `run-sample`), **not** `run-batch`. The manifest batches
(`P0_baseline` ... `P6_deferred_platform`) list every planned sample, but only
22 have specs, so `run-batch` reports the rest as `skipped (spec)` and exits 1
by design (a missing spec must never produce a green batch).

## 4. Development workflow

Every adaptation problem follows the same loop. The **skill is part of the
deliverable**: a fix that is not in the skill is not finished.

1. **Reproduce.** `run-sample --sample X` (or `verify --input file.cu`). Read
   `artifacts/X/{build.log,run.log,hipify.diff,evidence.json}`.
2. **Classify** with the failure table in the skill (stage: HIPIFY, redirect,
   rule, C1, C2, C3) and reduce to a minimal CUDA reproduction.
3. **Choose the mechanism** (skill §"Choosing a mechanism"): overlay header,
   pre-HIPIFY redirect, post-HIPIFY rule, spec capability, or "no route".
4. **Implement** it generically (the CUDA semantic class, not one sample), with
   tests: positive, negative, comment/string skipping, idempotence for rules.
5. **Re-run from preprocessing** on the target until C1/C2/C3 are real. Do not
   weaken a check.
6. **Write it into the skill in the same commit**: add an entry to
   `references/known-issues.md` (template inside), update the rule/overlay
   tables in `SKILL.md`, and update `docs/evidence/baseline.md` with date,
   environment and command.
7. Commit. A commit that changes `rules/`, `overlay/`, `redirects.py` or a spec
   without touching the skill or the evidence file is incomplete.

Rules of thumb that cost time before: the redirect must fire *before* HIPIFY
(HIPIFY erases `helper_cuda.h`); a rewrite must be proven on the target
(`warpSize`, header versions); a no-op stub that makes a self-check pass while
measuring nothing is not an acceptable fix.

## 5. State and open work

- Evidence for the 22 specs (all reach C1/C2/C3 on ROCm 10.0.0 / `gfx1201`) is
  in `docs/evidence/baseline.md`. Refresh it with `make run-specs` and
  `scripts/summarize_evidence.py` after any change to `rules/`, `overlay/`,
  `redirects.py` or a spec.
- Samples without a working route, and adaptations not yet implemented, are in
  `references/known-issues.md`. Taking one on is a new decision (section 9).
- `convert` is a developer preview; it stops at source conversion and does not
  build. Details: `docs/generic-conversion.md`.
- `make test` is expected fully green (integration tests skip when hipcc or
  hipify-clang are absent).
- Engineering process beyond unit-test CI (packaging, distribution) is not
  decided here.

## 6. Layout

```text
src/rocm10_samples_compat/
  redirects.py            pre-HIPIFY include routing
  overlay/rocm10_compat/  helper_cuda.h, helper_cuda_drvapi.h, parse_support.h
  rules/                  base, cpp (scanner helpers), ptx_intrinsics, registry
  conversion.py hipify.py shared conversion core + hipify runner
  models.py residuals.py cscan.py  conversion data models, residual scan, scanners
  compile_db.py           compile database / CMake configure / unit discovery
  stages.py               shared hipcc command / limitations / evidence writer
  project.py              `convert` (project level)
  verify.py               `verify` (single .cu)
  pipeline.py spec.py     sample runner and specs
  data/                   manifest + specs/*.json
tests/                    unittest; no GPU needed
docs/                     this file, generic-conversion.md, evidence/
skills/                   SKILL.md + references/
scripts/                  fetch_cuda_samples.sh, check_rocm10.sh, summarize_evidence.py
artifacts/                run output (git-ignored, regenerable)
third-party/              pinned cuda-samples checkout (git-ignored, read-only)
```

## 7. Architecture

```text
            cli.py  (argument parsing, exit codes)
   ┌──────────┼───────────┬─────────────────┐
pipeline.py  project.py  verify.py      environment / checkout / manifest
(sample,     (`convert`,  (one .cu,
 C1/C2/C3)   no build)    built + run)
   └──────────┴─────┬─────┘
                conversion.py        shared core: redirect -> HIPIFY -> rules
        ┌──────────┼──────────────┐
   redirects.py  hipify.py     rules/ (+ overlay/)
                    │
        stages.py  process.py  workspace.py  cuda_root.py   shared build/evidence + low-level helpers
```

Rules of the design:

- **One conversion core.** All three front-ends call `conversion.run_conversion`;
  redirect, HIPIFY and rules never behave differently between `run-sample`,
  `convert` and `verify`.
- **Dependencies point downward only.** `rules/` and `redirects.py` know nothing
  about HIPIFY or the front-ends; `process`, `workspace`, `cuda_root` know
  nothing about CUDA samples.
- **Policy lives in data.** Per-sample build/run/acceptance knowledge is only in
  `data/specs/*.json`; code stays generic.
- **Every mechanism leaves evidence**: redirect hits and rule hits are recorded
  in `evidence.json` / `reports/changes.jsonl`.

## 7. Architecture

```text
            cli.py  (argument parsing, exit codes)
   ┌──────────┼───────────┬─────────────────┐
pipeline.py  project.py  verify.py      environment / checkout / manifest
(sample,     (`convert`,  (one .cu,
 C1/C2/C3)   no build)    built + run)
   └──────────┴─────┬─────┘
                conversion.py        shared core: redirect -> HIPIFY -> rules
        ┌──────────┼──────────────┐
   redirects.py  hipify.py     rules/ (+ overlay/)
                    │
   stages.py  process.py  workspace.py  cuda_root.py   shared build/evidence + low-level helpers
```

- **One conversion core.** All three front-ends call `conversion.run_conversion`,
  so redirect, HIPIFY and rules behave identically in `run-sample`, `convert`
  and `verify`.
- **Dependencies point downward only.** `rules/` and `redirects.py` know nothing
  about HIPIFY or the front-ends; `process`, `workspace`, `cuda_root` know
  nothing about CUDA samples.
- **Policy lives in data.** Per-sample build/run/acceptance knowledge is only in
  `data/specs/*.json`.
- **Every mechanism leaves evidence**: redirect and rule hits are recorded in
  `evidence.json` / `reports/changes.jsonl`.
- `pipeline.py` and `verify.py` keep separate build/run stages on purpose (different
  inputs, `SampleSpec` vs `CaseSpec`, and different run semantics); what must not
  diverge (hipcc command layout, environment limitations, evidence writer) is in
  `stages.py`.

## 8. Known engineering gaps

1. **Manifest batches do not match the specs.** `P0..P6` list all 188 samples
   but 22 have specs, so `run-batch` mostly reports `skipped`. Either drop the
   batch names or add a `has_spec` view to `list-samples`.
2. **CI covers unit tests only.** Integration tests skip without hipcc /
   hipify-clang, so CI never regenerates evidence; `make run-specs` is manual.
3. **No schema for `evidence.json`.** `scripts/summarize_evidence.py` and the
   normalized `case`/`result` rely on its shape by convention.
4. `scripts/check_rocm10.sh` only wraps `check-env --strict`; `make env` does
   the same.

## 9. Open decisions

- Which adaptations in `references/known-issues.md` to implement first, and for
  hardware other than 32-lane `gfx1201`.
- The two samples blocked by sample-level source changes (`convolutionFFT2D`,
  `NV12toBGRandResize`): is a source change allowed, and by which mechanism?
  (The no-patch rule forbids patch files, not this question.)
- Whether to make the HIPIFY build in section 10 the default.

## 10. Locally built HIPIFY

`/home/mark/rocm/HIPIFY` carries three local commits on top of `amd-staging`
(`ae39b2f4`, `7406a392`, `3d861ff3`). They fix, inside hipify-clang, problems
that would otherwise need post-HIPIFY rules in this project:

| HIPIFY commit | Fix | Problem otherwise needing a rule |
|---|---|---|
| `ae39b2f4` | per-library include (`hipblas/hipblas.h`, also hipBLASLt/hipSOLVER/hipSPARSE); `--legacy-include-layout` keeps the flat names | `HIP-CUBLAS-INCLUDE-001` (see known-issues) |
| `7406a392` | `cudaMallocHost(p, n, flags)` no longer gets a redundant 4th argument | `HIP-HOSTMALLOC-ARITY-001` (see known-issues) |
| `3d861ff3` | `builtin_types.h` -> `hip/hip_vector_types.h` | `HIP-BUILTIN-TYPES-001` (see known-issues) |

**Build** (container `ubuntu2404`, LLVM 23 from ROCm; nothing is installed into
`/opt/rocm`): copy the tree to `/tmp/hipify-src`, then
`cmake -G Ninja -S /tmp/hipify-src -B /tmp/hipify-build -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH=/opt/rocm/lib/llvm`
and `ninja -C /tmp/hipify-build hipify-clang` (about 15 s).

**Pitfall:** the binary finds Clang's resource directory relative to its own
location. Run from the build directory it fails every translation with
`LLVM to work with not found` (all 22 samples blocked at `hipify`). Put it in a
directory whose `../lib/llvm/lib/clang` (or `../llvm/lib/clang`) points at
`/opt/rocm/core-10.0/lib/llvm/lib/clang`, e.g. `/tmp/rocm-test/bin/`, and put
that directory first on `PATH` (the project resolves `hipify-clang` through
`PATH`).

**Result with this binary, same container and target:**

- 186 unit tests pass (4 skipped).
- `make run-specs`: 22/22 reach C1/C2/C3.
- Against the run with the stock `hipify-clang`, all 22 samples' `hipified/`
  and `adapted/` files, rule hits, redirect hits, build commands and C3 results
  are identical (0 differences). None of the 22 retained samples exercises the
  three fixes, so this shows no regression, not that the fixes were needed.
- A probe file with `builtin_types.h`, `cublas_v2.h`, `cusparse.h`,
  `cusolverDn.h`, three `cudaMallocHost` forms and the `%laneid` asm gives, with
  the stock binary: flat includes, `builtin_types.h` left in place, and a 4th
  argument on the flags forms; with the local binary: subdirectory includes,
  `hip/hip_vector_types.h` and 3-argument calls. `HIP-PTX-INTRINSIC-001` fires
  once on both outputs (same line); the registry changes nothing else.

**Conflicts with this project: none found.** The three fixes touch text the
project's only rule does not match (`asm(...)` PTX statements); the
include redirect runs before HIPIFY and is unaffected; the overlay's
`rocm10GetErrorName` overloads are guarded by header macros (`HIPBLAS_H`,
`HIPSPARSE_H`, ...) that the subdirectory headers define, so they are unaffected
by the include path change. The project does not pass `--legacy-include-layout`,
which is correct for ROCm 10.

**Not verified:** none of the three fixes has been exercised through a sample
that needs it, because no spec needs them (samples such as `vectorAddDrv` and `simpleCallback` have none); the library headers
(`hipblas`/`hipsparse`/`hipsolver`) were only translated, never compiled or
linked. When such samples get specs, these fixes make the corresponding rules
unnecessary; mark the `known-issues.md` entries as fixed in HIPIFY.
