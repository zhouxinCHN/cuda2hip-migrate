# Agent Handoff

Read these files before making changes:

1. `docs/handoff-context.md`
2. `docs/development-plan.md`
3. `skills/cuda-samples-v12.9-rocm10/SKILL.md`

## Fixed decisions

```text
Target ROCm:           10.0.0
CUDA Toolkit baseline: 12.9
CUDA Samples:          v12.9
Samples commit:        cab7c66b4fcf35b09ea8fbc4c3c1a9272e92d997
Primary deliverable:   skills
```

## Current status

- **This is a validation repository.** Its job was to prove the migration route
  works. Formal development will happen in a separate new repository; see
  `docs/development-plan.md` (v2).
- The v12.9 manifest contains all 188 C++ samples.
- Environment check and manifest CLI are implemented.
- The validation pipeline works: pre-HIPIFY include routing, hipify-clang runner,
  deterministic rules, Common helper overlay, C1/C2/C3 evidence capture.
- A project-level `convert` command is implemented for arbitrary CUDA source
  trees. It supports recursive layout preservation, optional explicit
  `compile_commands.json` options, automatic CMake configuration into
  `<output>/.tmp/<project>/cmake-build` when a root `CMakeLists.txt` exists,
  response-file expansion, deterministic redirects/rules, migration and change
  reports, and a generated CMake dependency target. It does not build or run
  the result; see `docs/generic-conversion.md`.
- All tool-owned temporary files are redirected under the user-supplied output
  directory: `.tmp/<unit>/hipify`, `.tmp/<unit>/tmpdir` and
  `.tmp/<unit>/cmake-build`, with `TMPDIR/TMP/TEMP` set for direct child
  processes. Sample hipcc/run stages use `.tmp/<sample>/`.
- Docker-target verification: 167 tests, 166 passing, including real HIPIFY +
  hipcc for `vectorAdd`, an include-directory CUDA header, and an
  auto-configured CMake CUDA project. The one error is
  `test_cuda_12_9_official_syntax`, which reads `/home/mark/cuda-12.9/include`;
  on the target the CUDA 12.9 root is `/usr/local/cuda-12.9`. It is unrelated
  to the migration work and failed before P1.
- `make verify` and `make run-p0` exist; P1 batches run through
  `run-batch --batch P1_semantics_and_business|P1_probes`.
  `verify-checkout --checkout` is fixed,
  and `primary_gfx_architecture()` now preserves rocminfo agent order, so the
  discrete `gfx1201` is selected before the iGPU on the target.
- The pinned checkout verifies as `cab7c66b` / `v12.9` and stays pristine.
- **P0 now has target-environment evidence**: ROCm 10.0.0, `gfx1201`, real CUDA
  12.9 headers, no recorded limitations. See
  `docs/evidence/p0-baseline-rocm10-gfx1201.md`. The earlier ROCm 7.2.4 /
  `gfx1100` run is archived as interim-only.
- Validation result on the target: **all six P0 samples reach C3**;
  `run-batch --batch P0_baseline` exits 0.
- **P1 has been run on the target.** All nine P1 samples have specs, were
  executed on ROCm 10.0.0 / `gfx1201`, and carry `evidence.json`. Six reach C3
  (`simpleAtomicIntrinsics`, `simpleVoteIntrinsics`, `simpleTexture`,
  `simpleCudaGraphs`, `inlinePTX`, `vectorAddDrv`); three are blocked
  (`cdpSimplePrint` at C1, `convolutionFFT2D` and `NV12toBGRandResize` at C2).
  Both P1 batches exit 1 because a batch fails when a member is blocked. See
  `docs/evidence/p1-batch-rocm10-gfx1201.md`.
- P1 added two rules and one spec capability: `HIP-WARP-VOTE-MASK-001` (HIP
  requires a 64-bit vote mask type; faithful on 32-lane targets, measured
  `warpSize == 32` on `gfx1201`, not equivalent on 64-lane CDNA),
  `HIP-PTX-INTRINSIC-001` (closed table of PTX idioms, currently
  `mov.u32 %0, %%laneid;` → `__lane_id()`), and `build.module_objects`
  (Driver-API samples get their module image from `hipcc --genco`, placed in the
  run directory under the name the sample looks for).
- The remaining P1 blockers are not HIPIFY mapping gaps: `cdpSimplePrint` needs
  device-side launch, which HIP does not have and no flag enables;
  `convolutionFFT2D` describes a linear texture larger than its allocation and
  HIP crashes instead of returning an error; `NV12toBGRandResize` violates two
  device limits (`texturePitchAlignment = 256`, `maxTexture2DLinear` height
  `16384`) with values the sample hardcodes for a CUDA device.
- Decided 2026-11-26 (supersedes the 2026-11-25 decision): `hipProfilerStart()`
  still returns 801 on ROCm 10.0.0 — measured under `rocprofv3` too — so the
  "wait for the target environment" reason is gone. `HIP-PROFILER-ROCTX-001`
  maps `hipProfilerStart/Stop` to `roctxProfilerResume/Pause`, which keeps the
  instrumentation contract. A no-op stub was rejected: the sample self-check
  passes with instrumentation disabled, so it would report PASS while measuring
  nothing.
- **Validation is not delivery.** No support claim for the 188 samples exists.
- `docs/api-and-sample-changes.md` holds the cross-version API analysis and the
  separate CUDALibrarySamples baseline (commit `692a738f`); it is analysis, not a
  scope change to the v12.9 migration.

## Commands

```bash
make test
make list
make verify                 # pinned checkout check
make run-p0                 # P0 batch, writes artifacts/<sample>/evidence.json
python3 -m rocm10_samples_compat run-batch --batch P1_semantics_and_business
python3 -m rocm10_samples_compat convert --input DIR --output DIR
./scripts/fetch_cuda_samples.sh
./scripts/check_rocm10.sh
```

## Non-negotiable constraints

- Use CUDA Samples v12.9 only.
- Use ROCm 10.0.0 as target.
- Deliver reusable skills, deterministic rules, manifests and evidence.
- Do not use patch files as the migration mechanism.
- Do not run an AI model in the normal execution path.
- Do not modify the original cuda-samples checkout.
- Do not lower C1/C2/C3 to make a sample pass.
- Do not claim support beyond recorded evidence.
- Do not introduce v13.5 samples.
- Keep generated artifacts out of Git.

## Immediate next task

The generic converter is a developer preview, not a replacement for sample
acceptance. Remaining before expanding its scope:

1. Exercise `convert` against real multi-target projects and promote only
   generic, version-stable rules into HIPIFY.
2. Decide the three remaining P1 blockers. Each needs an explicit decision
   before any code: `convolutionFFT2D` and `NV12toBGRandResize` need a
   sample-level source change (one texture descriptor line; one pitch-alignment
   constant plus `-batch=5`), and whether that is allowed — and by which
   mechanism — is a policy question, not a technical one. `cdpSimplePrint` has
   no route. Do not infer support for the other 173 samples.
3. Review the development plan's stage table and workload estimates against
   the now-measured ROCm 10.0.0 target, the P1 results and generic-conversion
   scope.
4. Formal development (engineering structure, contribution process, version
   control, CI, distribution) belongs to the new repository, not this one.

Do not add automatic builds, C1/C2/C3 claims or CMakeLists rewriting to
`convert` without tests and recorded evidence. The converter deliberately stops
at source conversion.
