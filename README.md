# ROCm 10.0.0 CUDA Samples v12.9 Compatibility Project

Compatibility validation project for **CUDA Samples v12.9** on **ROCm 10.0.0**.

## Fixed decisions

| Item | Value |
|---|---|
| Target ROCm | `10.0.0` |
| CUDA Toolkit baseline | `12.9` |
| CUDA Samples | `v12.9` |
| CUDA Samples commit | `cab7c66b4fcf35b09ea8fbc4c3c1a9272e92d997` |
| Primary deliverable | Skills |
| Migration mechanism | HIPIFY + deterministic rules + evidence |
| Patch files as migration mechanism | Not allowed |

The project currently provides the repository scaffold, pinned sample manifest,
environment check, development plan, handoff context and the first skill, plus a
working P0 migration pipeline: pre-HIPIFY include routing, hipify-clang runner,
deterministic post-HIPIFY rules, a Common helper overlay and C1/C2/C3 evidence
capture.

It also has a project-level `convert` command for arbitrary CUDA source trees.
For a CMake project it can generate per-translation-unit options by configuring
into the user-selected output directory; an existing `compile_commands.json` is
an optional override. The converter produces HIP source, a migration report,
change log and a generated CMake dependency target; it does not build, run or
claim sample acceptance. See [docs/generic-conversion.md](docs/generic-conversion.md).

The `verify` command closes the loop for a single standalone `.cu` file: it
converts, builds with hipcc, runs and checks the result without requiring
`case.json`, a CMake project or a sample spec. Its evidence records stage
status, the verification strength (`verified`, `exit-status-only` or
`build-only`) and any limitations; it does not assign C1/C2/C3.

## Quick start

```bash
cd rocm10-cuda-samples-v12.9

make test
make verify
make list
./scripts/fetch_cuda_samples.sh
./scripts/fetch_cuda_library_samples.sh
```

On the ROCm 10.0.0 target machine:

```bash
make env
make run-p0
```

`make env` is strict: it fails unless ROCm 10.0.0 and all required tools are
present. `make run-p0` writes `artifacts/<sample>/evidence.json`; override
`ARTIFACTS` or `ARCH` when needed.

### Generic project conversion

```bash
PYTHONPATH=src python3 -m rocm10_samples_compat convert \
  --input ./cuda-app \
  --output ../cuda-app-hip \
  --cuda-root /usr/local/cuda-12.9
```

For a CMake project, the converter configures into
`<output>/.tmp/<project>/cmake-build` and reads the generated
`compile_commands.json`. Pass `--compile-commands FILE` to use an existing
database instead, or `--no-configure` to force explicit tree mode. All
tool-owned temporary files stay under the output directory.

The installed package also provides `rocm-cuda-migrate` as an alias. Conversion
success is not a build, runtime, numerical or support claim. The measured Docker
verification is in
[docs/evidence/generic-conversion-rocm10.md](docs/evidence/generic-conversion-rocm10.md).

### Standalone source verification

```bash
PYTHONPATH=src python3 -m rocm10_samples_compat verify \
  --input ./test.cu \
  --output ./artifacts/verify \
  --expect-stdout "PASS"
```

The input is one `.cu` file; sibling headers are staged with it. The source is
routed and HIPIFIED by the same conversion core as `convert` and the sample
pipeline, compiled with `hipcc`, run in `<output>/<case-id>/run`, and checked
against the requested exit code and stdout markers. `--include`, `--define`,
`--library`, `--flag` and `--run-arg` describe the build and run explicitly.
`--compile-only` stops after a successful build. Evidence is written to
`<output>/<case-id>/evidence.json` with the conversion change log beside it.

Exit status is 0 for `passed`, 1 for `failed`, and 2 for `blocked` (the source
could not be converted or built). A standalone case does not use C1/C2/C3:
`verification_strength=verified` means a run observed every declared check,
`exit-status-only` means only the process exit status was observed, and
`build-only` means the build succeeded but no run was requested.

## Cross-version API analysis

The v12.0/v12.9/v13.5 API and sample-change report is
[docs/api-and-sample-changes.md](docs/api-and-sample-changes.md). Raw scan data is
in `docs/evidence/cuda_samples_api_versions.json`.

## CLI

```text
rocm10-samples-compat check-env [--json] [--strict]
rocm10-samples-compat convert --input DIR --output DIR
    [--cuda-root DIR] [--compile-commands FILE | --no-configure]
    [--configure-arg ARG] [--include DIR] [--define NAME[=VALUE]]
    [--source PATTERN] [--exclude PATTERN] [--force] [--json]
rocm10-samples-compat show-manifest
rocm10-samples-compat list-batches [--json]
rocm10-samples-compat list-samples --batch <batch> [--json]
rocm10-samples-compat verify-checkout [--checkout DIR]
rocm10-samples-compat list-specs [--json]
rocm10-samples-compat verify --input FILE.cu [--output DIR] [--arch gfxNNNN]
    [--cuda-root DIR] [--include DIR] [--define NAME[=VALUE]]
    [--library NAME] [--flag FLAG] [--run-arg ARG] [--timeout SECONDS]
    [--expect-exit CODE] [--expect-stdout TEXT] [--case-id ID]
    [--compile-only] [--json]
rocm10-samples-compat run-sample --sample <name> [--artifacts DIR] [--arch gfxNNNN]
rocm10-samples-compat run-batch --batch <batch> [--artifacts DIR] [--arch gfxNNNN]
```

Installed entry points: `rocm10-samples-compat` and `rocm-cuda-migrate` (same
commands).

## P0 baseline result

Measured on the target: ROCm 10.0.0 / `gfx1201` / real CUDA 12.9 headers.

| Sample | C1 | C2 | C3 | Status |
|---|---|---|---|---|
| deviceQuery | PASS | PASS | PASS | rule-fixed |
| vectorAdd | PASS | PASS | PASS | rule-fixed |
| matrixMul | PASS | PASS | PASS | rule-fixed (profiler rule) |
| asyncAPI | PASS | PASS | PASS (exit status) | rule-fixed (profiler rule) |
| simpleStreams | PASS | PASS | PASS (exit status) | rule-fixed |
| scalarProd | PASS | PASS | PASS | rule-fixed |

`run-batch --batch P0_baseline` exits 0 and no evidence file records a
limitation. See
[docs/evidence/p0-baseline-rocm10-gfx1201.md](docs/evidence/p0-baseline-rocm10-gfx1201.md).
The earlier ROCm 7.2.4 / `gfx1100` run is archived in
[docs/evidence/p0-baseline-rocm7.2.4-gfx1100.md](docs/evidence/p0-baseline-rocm7.2.4-gfx1100.md)
and is interim-only.

## P1 batch result

Same target environment. Nine samples have specs and were executed; both P1
batches exit 1, because a batch fails when a member is blocked.

| Sample | C1 | C2 | C3 | Status | Blocked at |
|---|---|---|---|---|---|
| simpleAtomicIntrinsics | PASS | PASS | PASS | rule-fixed | — |
| simpleVoteIntrinsics | PASS | PASS | PASS | rule-fixed (`HIP-WARP-VOTE-MASK-001`) | — |
| simpleTexture | PASS | PASS | PASS | rule-fixed | — |
| convolutionFFT2D | PASS | FAIL | — | blocked | C2 |
| NV12toBGRandResize | PASS | FAIL | — | blocked | C2 |
| simpleCudaGraphs | PASS | PASS | PASS (exit status) | rule-fixed | — |
| inlinePTX | PASS | PASS | PASS | rule-fixed (`HIP-PTX-INTRINSIC-001`) | — |
| cdpSimplePrint | FAIL | — | — | blocked | C1 |
| vectorAddDrv | PASS | PASS | PASS | rule-fixed + generated code object | — |

Three remain blocked: `cdpSimplePrint` needs device-side launch, which HIP does
not have; `convolutionFFT2D` and `NV12toBGRandResize` violate texture limits with
values the sample hardcodes for a CUDA device. See
[docs/evidence/p1-batch-rocm10-gfx1201.md](docs/evidence/p1-batch-rocm10-gfx1201.md).

## P2 batch result

Same target environment. 19 of the batch's 20 members have specs and were
executed; `simpleMPI` is skipped, because the target has neither an MPI
implementation nor a launcher.

| Sample | C1 | C2 | C3 | Status | Blocked at |
|---|---|---|---|---|---|
| clock | PASS | PASS | PASS (exit status) | hipify-direct | — |
| cudaOpenMP | PASS | PASS | PASS | `-fopenmp`, `-fgpu-rdc`, fat binary | — |
| fp16ScalarProduct | PASS | PASS | PASS | rule-fixed | — |
| simpleAssert | PASS | FAIL | — | blocked | C2 |
| simpleAttributes | FAIL | — | — | blocked | C1 |
| simpleCallback | PASS | PASS | PASS | `HIP-CUDART-CB-001`, fat binary | — |
| simpleMultiCopy | PASS | PASS | PASS | rule-fixed | — |
| simpleOccupancy | PASS | PASS | PASS | `-fwrapv` | — |
| simplePrintf | PASS | PASS | PASS (exit status) | rule-fixed | — |
| simpleTemplates | PASS | PASS | PASS | rule-fixed | — |
| simpleZeroCopy | PASS | PASS | PASS (exit status) | rule-fixed | — |
| template | PASS | PASS | PASS (exit status) | rule-fixed | — |
| deviceQueryDrv | FAIL | — | — | blocked | C1 |
| topologyQuery | PASS | PASS | PASS (exit status) | rule-fixed | — |
| StreamPriorities | PASS | PASS | PASS (exit status) | rule-fixed | — |
| BlackScholes | PASS | PASS | PASS | rule-fixed | — |
| quasirandomGenerator | PASS | PASS | PASS (exit status) | rule-fixed | — |
| LargeKernelParameter | PASS | PASS | PASS | `HIP-GRID-CONSTANT-001` | — |
| alignedTypes | PASS | PASS | PASS | rule-fixed | — |
| simpleMPI | — | — | — | skipped | no MPI, no launcher |

Three remain blocked: `simpleAssert` trips a device assert, which aborts the
process instead of returning `hipErrorAssert`; `simpleAttributes` needs two
persisting-L2 calls HIP does not have; `deviceQueryDrv` needs the layered-texture
layer counts, which HIP exposes only in device properties. See
[docs/evidence/p2-batch-rocm10-gfx1201.md](docs/evidence/p2-batch-rocm10-gfx1201.md).

## Pinned sample manifest

All **188** v12.9 C++ samples are recorded in:

```text
src/rocm10_samples_compat/data/cuda-samples-v12.9.json
```

The manifest includes:

- category and static difficulty tier;
- CUDA feature and library flags;
- host-only classification;
- initial priority batches;
- fixed ROCm/CUDA/Samples versions.

Priority batches:

```text
P0_baseline                    6
P1_semantics_and_business      6
P1_probes                      3
P2_remaining_basic           20
P3_semantic_and_library      72
P4_special                   53
P5_high_risk_rewrite         14
P6_deferred_platform         14
```

## Repository layout

```text
.
|-- .github/workflows/ci.yml
|-- pyproject.toml
|-- Makefile
|-- README.md
|-- AGENTS.md
|-- docs/
|   |-- api-and-sample-changes.md
|   |-- development-plan.md
|   |-- generic-conversion.md
|   |-- handoff-context.md
|   |-- machine-resources.md
|   `-- evidence/
|-- scripts/
|   |-- analyze_cuda_library_samples.py
|   |-- analyze_cuda_samples_versions.py
|   |-- check_rocm10.sh
|   |-- fetch_cuda_library_samples.sh
|   `-- fetch_cuda_samples.sh
|-- skills/
|   `-- cuda-samples-v12.9-rocm10/SKILL.md
|-- src/rocm10_samples_compat/
|   |-- case.py
|   |-- checkout.py
|   |-- cli.py
|   |-- conversion.py
|   |-- cuda_root.py
|   |-- environment.py
|   |-- hipify.py
|   |-- manifest.py
|   |-- pipeline.py
|   |-- process.py
|   |-- project.py
|   |-- redirects.py
|   |-- sample_case.py
|   |-- source_case.py
|   |-- spec.py
|   |-- verify.py
|   |-- workspace.py
|   |-- data/cuda-samples-v12.9.json
|   |-- data/specs/*.json
|   |-- overlay/rocm10_compat/
|   |   |-- helper_cuda.h
|   |   |-- helper_cuda_drvapi.h
|   |   `-- parse_support.h
|   `-- rules/
`-- tests/
```

## What is not implemented

- sample adaptations beyond the P0, P1 and P2 specs (`simpleMPI` has none);
- automatic project build integration or CMakeLists rewriting for `convert`;
- per-target variants when one source file has incompatible compile options;
- Common helper overlay coverage beyond the P0/P1 surface (`nvrtc_helper.h` and
  `helper_cusolver.h` are not provided);
- golden generation and performance comparison;
- support claims for samples outside the P0 and P1 batches or for arbitrary
  applications.

## Required machine resources

See [docs/machine-resources.md](docs/machine-resources.md).

Existing machines:

- AMD Radeon RX 9070 XT, `gfx1201`, 16 GB — **the ROCm 10.0.0 target**;
- AMD Radeon RX 7900 XTX, `gfx1100`, 24 GB — the earlier interim environment;
- NVIDIA GeForce RTX 4060, 8 GB.

Requested machines:

- NVIDIA GeForce RTX 5070 Ti, 16 GB.

## Boundaries

- All P0 evidence is now ROCm 10.0.0 / `gfx1201`; nothing here transfers to
  `gfx1100` or to another ROCm version.
- All six P0 samples reach C3. `simpleStreams` and `asyncAPI` rest on exit status
  only; the other four carry the sample's own success marker.
- Six of the nine P1 samples reach C3; `simpleCudaGraphs` rests on exit status
  only. The other three stay blocked at the recorded stage and are not support
  claims.
- Sixteen of the nineteen executed P2 samples reach C3; four of them (`clock`,
  `simplePrintf`, `topologyQuery`, `StreamPriorities`) rest on exit status only.
  Three are blocked and `simpleMPI` is skipped — none of them is a support
  claim.
- `HIP-WARP-VOTE-MASK-001` is measured on `gfx1201` only, where the wavefront is
  32 lanes (`warpSize == 32`). It is not claimed for 64-lane CDNA targets.
- Do not claim support for all 188 samples: P0, P1 and P2 together cover 35
  samples, and not all of them pass.
- Do not reuse v12.0 patches or results as v12.9 evidence.
- Do not introduce v13.5 samples into this baseline.
- No license has been selected for the standalone repository.

See [AGENTS.md](AGENTS.md), [development plan](docs/development-plan.md) and
[handoff context](docs/handoff-context.md) before continuing.
