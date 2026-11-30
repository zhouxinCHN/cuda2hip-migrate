# Agent Handoff Context

This document is the takeover context for the next agent. It records decisions,
current state, useful prior findings and known gaps. It intentionally omits long
history that does not change implementation decisions.

## 1. Fixed decisions

```text
Target ROCm:          10.0.0
CUDA Toolkit:         12.9
CUDA Samples:         v12.9
Samples commit:       cab7c66b4fcf35b09ea8fbc4c3c1a9272e92d997
Primary deliverable:  skills
```

- Use C++ cuda-samples v12.9 only.
- Deliver reusable skills, deterministic rules, manifests and evidence.
- Do not use patch files as the migration mechanism.
- Do not run AI models in the normal execution path.
- Do not change the original cuda-samples checkout.
- Do not lower C1/C2/C3 to make a sample pass.

## 2. Why v12.9

- CUDA Samples v12.9 uses CMake and the `Samples/` layout.
- It contains 188 C++ samples and no Python sample tree.
- It remains within the CUDA 12.9 source baseline.
- v13.5 introduces CUDA 13.5, `cpp/` + `python/`, CUDA Tile and newer CCCL,
  and is outside the current fixed baseline.

## 3. Current project state

Implemented:

- Python package scaffold;
- pinned v12.9 manifest with 188 samples;
- priority batches;
- environment check;
- manifest CLI;
- unit tests (no GPU required);
- development plan;
- machine resource plan;
- first skill document;
- P0 pipeline: pinned-checkout verification, CUDA-root resolution for
  hipify-clang, pre-HIPIFY include routing, HIPIFY runner, deterministic rule
  engine, Common helper overlay, C1/C2/C3 execution and evidence capture;
- per-sample specs for the P0 and P1 batches;
- P1 overlay coverage: the driver-API helper header, hipFFT error names, a
  generic `check()`, `run.data_dirs` for samples that read sample data, and
  `build.separable_compilation` for `-fgpu-rdc`;
- P1 rules `HIP-CUDART-CB-001`, `HIP-BUILTIN-TYPES-001`,
  `HIP-WARP-VOTE-MASK-001` and `HIP-PTX-INTRINSIC-001`;
- P2 rule `HIP-GRID-CONSTANT-001` and spec capabilities `build.extra_flags`
  (`-fopenmp`, `-fwrapv`) and `build.all_device_architectures` (a code object per
  enumerated GPU for multi-device samples);
- `build.module_objects`: a spec declares the device code object a Driver-API
  sample loads, the pipeline builds it with `hipcc --genco` and places it in the
  run directory under the name the sample looks for;
- P0 baseline evidence on ROCm 10.0.0 / `gfx1201` (target, all six at C3), the
  P1 batch evidence on the same target (six at C3, three blocked), and the P2
  batch evidence (sixteen at C3, three blocked, one skipped);
- normalized internal `CaseSpec`/`CaseResult` models in `case.py`, with a
  CUDA Samples adapter in `sample_case.py`; sample evidence now records `case`
  and `result` while the existing `c1`/`c2`/`c3` fields remain unchanged;
- standalone source adapter in `source_case.py`: one `.cu` file is sufficient,
  with no `case.json`, CMake project or compile database; optional include,
  define, library, build-flag, run-argument and expected-check values are
  explicit argv tokens supplied by the caller;
- standalone verification loop in `verify.py` and the `verify --input` CLI:
  one `.cu` file is staged with its sibling headers, converted by the shared
  core, built with hipcc, run in `<output>/<case-id>/run`, and checked against
  the declared exit code and stdout markers. Evidence records stage status,
  semantic status, `verification_strength` (`verified`, `exit-status-only` or
  `build-only`) and limitations; it deliberately assigns no C1/C2/C3 level;
  `--compile-only` stops after a successful build, and exit status is 0 for
  `passed`, 1 for `failed`, 2 for `blocked`;
- shared source-conversion core in `conversion.py`: pre-HIPIFY routing,
  per-unit and standalone-header HIPIFY, deterministic rules, residual-CUDA
  inspection and requirement collection operate on a caller-supplied tree and
  translation units. `project.py` owns only discovery, compile-database and
  CMake configuration, reports and the CLI-facing outcome; `pipeline.py`
  owns sample copying, build/run and evidence. Both `convert` and the CUDA
  Samples pipeline delegate their conversion stages to the same core, using
  flat/recursive, global/per-unit and fail-fast/continue policies where their
  behavior differs;
- project-level `convert` developer preview for arbitrary source trees:
  recursive layout, optional explicit compile database, automatic CMake
  configuration when a root `CMakeLists.txt` exists, response-file expansion,
  report/change log, requirements aggregation and generated CMake dependency
  target; no build or run step (`docs/generic-conversion.md`);
- output-root temporary policy: `convert` uses
  `<output>/.tmp/<project>/{cmake-build,hipify,tmpdir}`; sample acceptance uses
  `<artifacts>/.tmp/<sample>/{hipify,hipcc,run}`. HIPIFY gets both `--temp-dir`
  and `TMPDIR`, and child CMake/hipcc/run processes inherit `TMPDIR/TMP/TEMP`;
- Verification: the local suite is 228 tests with 5 environment skips; on the
  Docker target every test runs except the pre-existing
  `test_cuda_12_9_official_syntax` setup error (it reads
  `/home/mark/cuda-12.9/include`, while the target toolkit is
  `/usr/local/cuda-12.9`). Real HIPIFY + hipcc integration covers `vectorAdd`,
  an include-directory CUDA header, an auto-configured CMake CUDA project and
  one standalone `.cu` through `verify_source_case`.
  P0, P1 and P2 remain at their recorded C1/C2/C3 results after the shared-core
  migration, and the converted sample trees are byte-identical to the earlier
  evidence runs.

Not implemented:

- golden numeric comparison (no NVIDIA driver on the validation host);
- sample specs beyond P0, P1 and P2 (19 of the 20 P2 members; `simpleMPI` has
  none);
- overlay coverage beyond the P0/P1 helper surface;
- automatic project builds, CMakeLists rewriting or support claims in the
  generic `convert` command.

## 4. Reference prototype

A previous prototype exists outside this project:

```text
/home/mark/cuda2hip-migrate
```

It targets CUDA Samples v12.0. Treat it as a reference implementation only:

- useful architecture: source/preprocessed/hipified/adapted separation;
- useful rules: `HIP-HOSTMALLOC-ARITY-001`, `HIP-CUBLAS-INCLUDE-001`;
- useful preprocessing: pre-HIPIFY include redirect;
- useful tests and evidence structure;
- **do not reuse v12.0 patches or results as v12.9 evidence**.

If the prototype is unavailable on the new machine, continue from this project
and the development plan.

## 5. Technical lessons that must be preserved

1. `-I` only resolves headers; it does not migrate Common helpers.
2. HIPIFY can rewrite `#include <helper_cuda.h>` to
   `#include <hip/hip_runtime_api.h>`, removing helper definitions.
3. A sample that calls `checkCudaErrors` or `findCudaDevice` needs an overlay
   plus a pre-HIPIFY include redirect.
4. A declared redirect that never matches must fail, not only warn — but the
   check is on the rewritten tree, not on the pattern: a declared header that
   *survives* rewriting means no redirect fired. A sample that legitimately does
   not include a helper (e.g. `vectorAddDrv` and `helper_cuda.h`) must not fail,
   so the defaults are optional and `remaining_redirect_headers()` carries the
   invariant. An earlier version of this check also tested the pre-rewrite text,
   which reported a correctly rewritten header as remaining.
5. `expected` must account for both redirects and post-HIPIFY rules.
6. Sample spec relative paths must resolve consistently when the CLI is run from
   another working directory.
7. `findCudaDevice` must accept the flag forms used by cuda-samples, including
   `-device=N` and `--device=N`.
8. Rules must skip comments, strings and literals and be idempotent.
9. `matrixMul` on the previous environment was blocked at C2 by
   `hipProfilerStart()` returning 801. Do not hide that with a no-op rule
   without an explicit decision.
10. No support claim may exceed recorded evidence.

## 5a. Measured pipeline facts (ROCm 7.2.4, added after P0)

Each item states what was observed. Do not upgrade an observation into a general
claim about hipify-clang without a minimal reproduction.

**Tool requirements**

1. A CUDA root needs `bin/`. Complete root: `CUDA SDK version detected: 19`,
   exit 0, output written. Root without `bin/`: detection 0,
   `cannot find libdevice` / `cannot find CUDA installation`, **exit 1, no
   output**. The resolver rejects a `bin/`-less root up front.
2. HIPIFY keeps skipped conditional blocks verbatim and HIP does not define
   `CUDART_VERSION`, so `#if CUDART_VERSION < 5000` becomes live. Both the parse
   and the build define `CUDART_VERSION=12090`.
3. `--skip-excluded-preprocessor-conditional-blocks` is required for the
   Windows-only code in v12.9 samples.
4. `--local-headers` is required for quoted headers; the translated header is
   written next to its input with a `.hip` suffix and must be moved. It does
   not detect a header reached only through `-I`; the generic converter gives
   such CUDA headers a standalone pass and reports conflicts.
5. Two output markers are treated as failure (`[HIPIFY] error`,
   `Error while processing`), plus a missing or empty output file. A bare
   `error:` line is benign: successful runs print `ptxas`/`nvlink`
   architecture diagnostics that start that way.

**Project conventions, not tool requirements**

6. `--cuda-path` is always absolute here for reproducibility. This hipify-clang
   also accepted a relative path in a minimal run.
7. The source directory is kept off hipify's `-I` path. It did break the v12.9
   `vectorAdd` run, but the same flag on a minimal source succeeded, so the
   trigger is sample-specific.
8. ROCm HIP headers are kept off hipify's include path. Making them reachable
   fails only when the translated source includes `<hip/hip_runtime.h>`:
   `__HIP_PLATFORM_NVIDIA__` selects HIP's NVIDIA shim, which references CUDA
   12.x-only identifiers absent from the installed 12.0 headers.
9. The overlay header branches on `__HIPCC__` (real bodies for the build,
   declaration-only stubs for the parse). A unit test pins names, arity and the
   intentional `check(int)` / `check(hipError_t)` difference; it does not prove
   behavioural equivalence.

**Open deviation**

10. `CUDART_VERSION=12090` is defined while the parsed headers are 12.0. That
    reproduces 12.9 conditional semantics with 12.0 headers and can disagree.
    Strict validation needs real CUDA 12.9 headers.
11. `matrixMul` and `asyncAPI` are blocked at C2 by `hipProfilerStart()`
    returning 801 on ROCm 7.2.4, reproducing the v12.0 prototype finding.
    **Decided 2026-11-25: keep blocked** until the P0 batch is re-run on ROCm
    10.0.0. rocTX mapping and no-op stubs are both rejected for now; reopening
    requires a rule id plus a test, not an ad-hoc edit.
12. `hipify-clang --temp-dir` alone does not contain Clang's preprocessing
    temporary file; the child also needs `TMPDIR`. The converter sets both.
13. CMake's CUDA compile commands commonly hide `-I` in
    `--options-file CMakeFiles/<target>.dir/includes_CUDA.rsp`; automatic
    configuration is unsafe unless response files are expanded before option
    extraction.

## 5b. Measured pipeline facts (ROCm 10.0.0 / gfx1201, added after P1)

Items 10 and 11 above are stale on the target: real CUDA 12.9 headers are
installed, and `HIP-PROFILER-ROCTX-001` keeps the instrumentation contract (see
`docs/evidence/p0-baseline-rocm10-gfx1201.md`).

14. hipify-clang re-parses its own output in HIP mode, where the CUDA umbrella
    header no longer supplies host libc declarations. A sample that calls
    `printf()` without including `<stdio.h>` fails translation until
    `-- -include rocm10_compat/parse_support.h` is passed. `--extra-arg` is
    rejected by this build as an unknown argument; the `--` form works.
15. A CUDA math-library sample cannot be parsed without the matching CUDA math
    headers. Install `libcufft-12-9`/`libcufft-dev-12-9` (and the equivalents)
    before concluding that a translation failed.
16. HIP requires a **64-bit mask type** for `__any_sync`/`__all_sync`/
    `__ballot_sync` (`amd_warp_sync_functions.h` `static_assert`); CUDA's mask
    is 32-bit. The wavefront on `gfx1201` is **32 lanes**, measured
    (`warpSize == 32` host and device), and HIP truncates the mask itself on
    such a target (`__hip_adjust_mask_for_wave32`), so casting the mask value is
    exactly CUDA's semantics. `HIP-WARP-VOTE-MASK-001` does that and
    `simpleVoteIntrinsics` reaches C3. The cast is **not** equivalent on a
    64-lane CDNA wave, where a 32-bit mask value leaves lanes 32-63 out of the
    mask. An earlier note in this repository claimed the wave was 64 lanes and
    that a half-wave emulation was needed; both were wrong.
17. Pitch2D textures are bounded by two device properties on `gfx1201`:
    `texturePitchAlignment = 256` (so `pitchInBytes % 256 == 0`, for every
    channel width) and `maxTexture2DLinear = {16384, 16384, 262144}`
    (height ≤ 16384 elements). `hipMallocPitch` returns an aligned pitch; a
    caller using a raw `width`-sized pitch (as `NV12toBGRandResize` does, poised
    at 32-byte alignment for a CUDA device) fails. Both limits are queryable, so
    "hardcoded for NVIDIA" is the real defect, and HIP also accepts a pitch
    *smaller* than the width — the validation is not symmetric.
18. A linear texture whose `sizeInBytes` exceeds its allocation **crashes the
    process** instead of returning `hipErrorInvalidValue`, and one byte over is
    enough. Confirmed with a minimal reproduction; relevant to
    `convolutionFFT2D`, whose descriptor is itself wrong (it describes
    `DY*(DX+padding)` over a `DY*DX` buffer, which CUDA never validates).
19. `CUDART_CB` has no HIP counterpart and must be removed (Linux expands it to
    nothing). `<builtin_types.h>` is CUDA-only and maps to
    `<hip/hip_vector_types.h>`.
20. Samples that read `data/` need `run.data_dirs`; a declared directory that is
    missing must fail rather than be skipped. CDP samples need
    `build.separable_compilation` so `-fgpu-rdc` reaches hipify-clang too —
    otherwise the run stops in hipify's re-parse and the evidence points at the
    wrong stage.
21. Device-side kernel launch is the one gap with no route: the compiler rejects
    it ("device-side kernel call/launch is not supported", reported while
    compiling for the host), `-fgpu-rdc` does not change that, and HIP has no
    equivalent.
22. PTX inline asm is not all-or-nothing. `inlinePTX` contains exactly one
    statement, `asm("mov.u32 %0, %%laneid;" : "=r"(x))`, and `__lane_id()` is its
    exact equivalent on a 32-lane target. `HIP-PTX-INTRINSIC-001` is a closed
    table of such idioms (one entry), not a PTX translator: anything else still
    fails at C1.
23. The Driver-API fatbin is a build-step problem, not a format problem: the
    sample reads a file into memory and passes the bytes to
    `hipModuleLoadData`, which parses a code object. `hipcc --genco` produces
    one, and `build.module_objects` names the output as the sample expects
    (`vectorAdd_kernel64.fatbin`).

## 5c. Measured pipeline facts (ROCm 10.0.0 / gfx1201, added after P2)

24. A HIP device assert is fatal. `simpleAssert` trips an assert in four
    threads: the message prints, then the HSA queue raises
    `HSA_STATUS_ERROR_EXCEPTION`, the process gets SIGABRT (-6) and
    `hipDeviceSynchronize` never returns. `hipErrorAssert` exists in the headers
    but the sample can never observe it. Tried without change:
    `HIP_LAUNCH_BLOCKING=1`, `AMD_SERIALIZE_KERNEL=3`, `HSA_ENABLE_SDMA=0`.
25. HIP has the persisting-L2 **window** but not the limit or the reset:
    `hipAccessPolicyWindow` and `hipStreamSetAttribute` exist, `gfx1201` reports
    `persistingL2CacheMaxSize = 8388608`, but `hipLimit_t` has no persisting size
    (unknown limits return `hipErrorUnsupportedLimit`) and there is no
    `hipCtxResetPersistingL2Cache`. `simpleAttributes` therefore stops at C1, and
    it would not take its own waive path, so a no-op substitute would fake a
    pass.
26. HIP exposes layered-texture layer counts only in `hipDeviceProp_t`
    (`maxTexture1DLayered = {16384, 8192}`, `maxTexture2DLayered = {16384, 16384,
    8192}`). `hipDeviceAttributeMaxTexture1DLayered/2DLayered` return **0** from
    `hipDeviceGetAttribute`, and HIPIFY marks the CUDA layer-count attributes as
    unsupported. `deviceQueryDrv` stops at C1 on exactly those two.
27. A multi-device sample needs a code object per enumerated GPU. Built for
    `gfx1201` alone, a launch on the `gfx1036` iGPU fails with
    `hipErrorInvalidKernelFile` (218) and the sample reads stale buffers.
    `build.all_device_architectures` emits one `--offload-arch` per rocminfo
    architecture (CUDA's equivalent is its `CMAKE_CUDA_ARCHITECTURES` list).
28. A sample's own host-side check can be defeated by signed-overflow UB, not
    by HIP: `simpleOccupancy` compares `array[i] != i * i` for `i < 1,000,000` in
    32-bit `int`. clang (hipcc's host compiler) folds the comparison against the
    64-bit value and prints the truncated one, so it reports
    `element 65536 expected 0 actual 0 / Test failed`; g++ at `-O2`/`-O3` passes.
    `-fwrapv` restores the CUDA build's behaviour.
29. HIP rejects `__grid_constant__` outright ("unknown type name"). HIP kernel
    arguments are copied once into the kernarg segment and read-only there, so
    removing the qualifier is faithful; `LargeKernelParameter` then passes,
    including its 32 KB parameter path.
30. OpenMP needs no package: ROCm's clang ships `omp.h` and `libgomp.so`, so
    `-fopenmp` builds `cudaOpenMP`. MPI has no such fallback: neither `mpicc`,
    `mpirun` nor `mpi.h` is present, so `simpleMPI` is skipped and needs a
    decision.

## 6. Baseline batches

P0 (all six at C3 on the target; `run-batch` exits 0):

```text
deviceQuery
vectorAdd
matrixMul
asyncAPI
simpleStreams
scalarProd
```

P1 semantics/business (batch exits 1 — two of six blocked, four here at C3):

```text
simpleAtomicIntrinsics   C3
simpleVoteIntrinsics     C3 (HIP-WARP-VOTE-MASK-001)
simpleTexture            C3
convolutionFFT2D         blocked C2 (linear texture size > allocation)
NV12toBGRandResize       blocked C2 (pitch2D needs pitch % 256 == 0)
simpleCudaGraphs         C3 (exit status only)
```

P1 probes (batch exits 1 — one of three blocked):

```text
inlinePTX       C3 (HIP-PTX-INTRINSIC-001: laneid idiom)
cdpSimplePrint  blocked C1 (device-side launch; no HIP equivalent)
vectorAddDrv    C3 (build.module_objects: hipcc --genco code object)
```

See `docs/evidence/p1-batch-rocm10-gfx1201.md`.

P2 remaining basic (batch exits 1 — three blocked, one skipped, sixteen at C3):

```text
clock                 C3 (exit status only)
cudaOpenMP            C3 (own correctResult; -fopenmp, -fgpu-rdc, fat binary)
fp16ScalarProduct     C3 (&&&& fp16ScalarProduct PASSED)
simpleAssert          blocked C2 (device assert aborts the process)
simpleAttributes      blocked C1 (no persisting-L2 limit or reset in HIP)
simpleCallback        C3 (own success flag; HIP-CUDART-CB-001 x2, fat binary)
simpleMultiCopy       C3 (own test())
simpleOccupancy       C3 (Test PASSED; needs -fwrapv)
simplePrintf          C3 (exit status only)
simpleTemplates       C3 (Test Results: 0 Failures)
simpleZeroCopy        C3 (own norm check)
template              C3 (own compareData)
deviceQueryDrv        blocked C1 (layered layer-count attributes)
topologyQuery         C3 (exit status only)
StreamPriorities      C3 (exit status only)
BlackScholes          C3 (Test passed)
quasirandomGenerator  C3 (own L1-norm check)
LargeKernelParameter  C3 (Test passed!; HIP-GRID-CONSTANT-001 x2)
alignedTypes          C3 (Test passed)
simpleMPI             skipped (no MPI implementation, no launcher)
```

See `docs/evidence/p2-batch-rocm10-gfx1201.md`.

## 7. Machine resources

Existing:

- AMD Radeon RX 7900 XTX, `gfx1100`, 24 GB;
- NVIDIA GeForce RTX 4060, 8 GB.

Requested:

- AMD Radeon RX 9070 XT, `gfx1201`, 16 GB;
- NVIDIA GeForce RTX 5070 Ti, 16 GB.

Reasons:

- RX 7900 XTX cannot cover RDNA4 / `gfx1201`;
- RTX 4060 is an 8 GB low-memory reference and cannot replace a 16 GB
  same-tier comparison;
- some ROCm 10.0.0 cases have reported partial support on current AMD
  platforms;
- RX 9070 XT and RTX 5070 Ti provide a 16 GB comparison pair.

Official ROCm 10.0.0 support must still be confirmed before procurement or
acceptance.

## 8. Next actions

Done on the target machine:

1. `make test` with the project-conversion suite and real integration test.
2. `make verify` (pinned checkout).
3. `make run-p0` on ROCm 10.0.0 / `gfx1201`.
4. `make run-batch --batch P1_semantics_and_business` and `--batch P1_probes`
   on ROCm 10.0.0 / `gfx1201`; both exit 1 by design (blocked members).
5. `run-batch --batch P2_remaining_basic` on ROCm 10.0.0 / `gfx1201`; exits 1 by
   design (three blocked members, `simpleMPI` skipped).
6. `verify --input` on a standalone `.cu` file: conversion, hipcc build, run
   and stdout check produce `verification_strength=verified` and exit 0.

Remaining:

1. Decide the three remaining P1 blockers. `convolutionFFT2D` and
   `NV12toBGRandResize` each need one sample-level source change (texture
   descriptor; pitch-alignment constant plus `-batch=5`), so the decision is
   policy: whether a reviewed, exact-match source adaptation is an allowed
   mechanism, and where it is recorded. `cdpSimplePrint` has no route and should
   stay recorded as a capability gap.
2. Exercise `convert` on real multi-target projects and promote stable generic
   rules into HIPIFY.
3. Keep `convert` source-only: do not add C1/C2/C3 claims or automatic build
   rewriting without separate evidence.
4. Decide `simpleMPI`: it needs an MPI installation (a recorded environment
   change) and a launcher in the run stage, which the spec format does not model.
5. `test_cuda_12_9_official_syntax` reads `/home/mark/cuda-12.9/include`, which
   does not exist here (the CUDA 12.9 root is `/usr/local/cuda-12.9`), so it
   errors on this host. It is unrelated to the migration work and was failing
   before P1.

## 9. Context retained

Retained because it affects implementation:

- version pinning;
- sample counts and priority batches;
- ROCm 10.0.0 target;
- v12.9 directory/build layout;
- Common helper overlay and redirect lessons;
- C1/C2/C3 acceptance;
- machine resource constraints;
- no-patch/no-runtime-AI rules;
- known blocked and partial-support boundaries.

## 10. Context intentionally dropped

Dropped because it does not change implementation:

- historical discussion of ZLUDA;
- long comparisons of unrelated compatibility-layer designs;
- v12.0-specific sample patches;
- v13.5 sample details beyond the decision not to use them;
- repeated API explanations already captured as engineering rules.
