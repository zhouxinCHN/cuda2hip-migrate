---
name: cuda-samples-v12.9-rocm10
description: Use when adapting, running or reviewing CUDA Samples v12.9 on ROCm 10.0.0 with HIPIFY, deterministic rules and C1/C2/C3 evidence; covers pinned versions, pre-HIPIFY include routing, the Common helper overlay, hipify-clang environment traps, rule promotion, failure classification and support boundaries.
---

# CUDA Samples v12.9 on ROCm 10.0.0

## Fixed versions

```text
Target ROCm:          10.0.0
CUDA Toolkit:         12.9
CUDA Samples:         v12.9
Samples commit:       cab7c66b4fcf35b09ea8fbc4c3c1a9272e92d997
Primary deliverable:  ROCm compatibility stack and development skills
```

Do not use v13.5 samples or v12.0 patches in this baseline.

## When to use

Use this skill for any C++ cuda-samples v12.9 adaptation or review. The project
manifest contains all 188 samples and their priority batches.

## Project commands

```bash
make test                                                     # unit tests, no GPU needed
make list                                                     # priority batches
make verify                                                   # pinned checkout check
make run-p0                                                   # P0 batch and evidence
python3 -m rocm10_samples_compat verify-checkout               # pin check, rejects dirty/detached-wrong
python3 -m rocm10_samples_compat list-specs
python3 -m rocm10_samples_compat run-sample --sample vectorAdd
python3 -m rocm10_samples_compat run-batch --batch P0_baseline
python3 -m rocm10_samples_compat check-env --strict            # fails on non-target ROCm
python3 -m rocm10_samples_compat convert --input DIR --output DIR \
  [--cuda-root DIR] [--compile-commands FILE | --no-configure] \
  [--configure-arg ARG]
python3 -m rocm10_samples_compat verify --input FILE.cu [--output DIR] \
  [--include DIR] [--define NAME[=VALUE]] [--library NAME] [--flag FLAG] \
  [--run-arg ARG] [--expect-exit CODE] [--expect-stdout TEXT] \
  [--compile-only] [--json]
```

`run-sample` and `run-batch` exit non-zero when any sample fails C3 or has no
spec (recorded as `status=skipped`, `blocked_at=spec`). A missing spec cannot
produce a successful batch. `convert` converts source only and exits 2 on a
blocking conversion issue; its success is not a build or support claim. With a root `CMakeLists.txt`, `convert`
automatically runs CMake configure into
`<output>/.tmp/<project>/cmake-build` to obtain compile commands. Use
`--no-configure` to force explicit tree mode; an existing
`--compile-commands` database wins over configuration.

`verify` is the standalone execution path for one `.cu` file: it stages the
source with sibling headers, converts it with the shared core, builds with
hipcc, runs in `<output>/<case-id>/run` and checks exit code and stdout
markers. Evidence records stage and semantic status plus
`verification_strength` (`verified`, `exit-status-only`, `build-only`) and
does not assign C1/C2/C3. Exit status is 0 for `passed`, 1 for `failed`, 2 for
`blocked` (conversion or build failure). `--compile-only` stops after a
successful build.

## Pipelines

Sample acceptance:

```text
pinned cuda-samples v12.9 (read-only)
  -> source/        verbatim copy of the sample directory
  -> preprocessed/  pre-HIPIFY include routing
  -> hipified/      hipify-clang output
  -> adapted/       deterministic post-HIPIFY rules
  -> hipcc build    C1
  -> run            C2
  -> C3 marker / exit status
  -> evidence.json
```

Project conversion (`convert`, no build/run):

```text
arbitrary CUDA input tree (read-only)
  -> optional .tmp/<project>/cmake-build/compile_commands.json
  -> .migration/source/
  -> .migration/preprocessed/
  -> .migration/hipified/
  -> src/                  converted tree, relative layout preserved
  -> reports/migration.json, changes.jsonl, hipify.log, configure.log
  -> rocm-migration.cmake  compatibility dependencies for the real build
```

Every stage keeps its own directory. All tool-owned temporary data is under the
user-selected output: CMake build files, HIPIFY `--temp-dir`, and child
`TMPDIR/TMP/TEMP`. CMake configure executes project CMake code and is therefore
not a sandbox. The original input/checkout is never written to, and no patch
file exists anywhere in either pipeline. See `docs/generic-conversion.md` for
compile-database behavior and limitations.

## Agent failure-analysis workflow

Use this loop when preprocessing, HIPIFY conversion, extended conversion,
compilation or execution fails.

```text
preprocess -> HIPIFY -> extended conversion -> compile and run
     ^                                             |
     |                                             +-- success: finish and record evidence
     |                                             |
     +---------- modify and retest <---------------+-- failure: agent analysis
```

1. **Locate the failed stage.** Read the preprocessing report, HIPIFY output,
   `build.log` and `run.log`. Keep the original source, converted source, commands
   and complete logs.
2. **Build a minimal reproduction.** Reduce the failure to the CUDA construct or
   API involved and write down its required semantics.
3. **Choose the implementation site:**

   | Finding | Implementation site |
   |---|---|
   | Missing or incorrect systematic HIPIFY mapping | HIPIFY mapping or conversion logic |
   | Source structure left after HIPIFY, or a post-HIPIFY pattern | Extended conversion tool |
   | Missing declaration, signature, constant, library symbol or runtime behavior | ROCm API implementation |

   One failure may require coordinated changes in more than one component.
4. **Implement a general fix.** Cover the CUDA semantic class rather than a single
   sample. Add positive and negative tests, idempotence tests for conversion
   rules, and semantic tests for API or runtime changes.
5. **Retest from preprocessing.** Run the complete conversion, build and execution
   flow again. Finish only after C1/C2/C3 passes, then save the evidence.
6. **Promote the result into this skill.** Record the failure signature, minimal
   reproduction, analysis path, modified component, test and code revisions, and
   the final verification command. Later upgrades start from this record.

The agent performs failure analysis during development. Accepted fixes become
versioned HIPIFY, extended-tool or ROCm code; normal conversion, compilation and
execution then run without an agent.

## Non-negotiable rules

1. Preserve the original cuda-samples checkout unchanged.
2. `-I` is header lookup only; it is not Common helper migration.
3. HIPIFY maps `helper_cuda.h` to `hip/hip_runtime_api.h` and drops every helper
   definition the sample calls.
4. A sample that calls Common helpers needs an overlay plus a pre-HIPIFY include
   redirect.
5. A declared redirect that never matches must fail the run.
6. Pre-HIPIFY redirects and post-HIPIFY rules must both be recorded in evidence.
7. No patch files.
8. No AI model in the normal execution path. Agents analyze development failures;
   accepted fixes are committed as deterministic tool or ROCm code.
9. Rules must skip comments, strings and literals, and be idempotent.
10. Every rule requires positive, negative and idempotence tests.
11. Do not lower C1/C2/C3 to make a sample pass.
12. Do not claim support beyond recorded evidence.

## hipify-clang environment facts

Each claim below is followed by what was actually observed. Unless a claim says
otherwise, the observation is from ROCm 7.2.4 / hipify-clang 22.0.0git; the
temporary-directory and CMake response-file facts were measured on ROCm 10.0.0
/ hipify-clang 23. Distinguish *tool requirements* from *project conventions*;
only the former may be stated as a fact about hipify-clang.

### Tool requirements

1. **A CUDA root needs `bin/`.** With `include/`, `nvvm/libdevice/` and `bin/`
   the run reports `CUDA SDK version detected: 19`, exits 0 and produces output.
   Without `bin/` it reports `CUDA SDK version detected: 0`, prints
   `cannot find libdevice` / `cannot find CUDA installation`, **exits 1 and
   produces no output.** The runner refuses a root without `bin/` rather than
   discovering this later.
2. **Skipped conditional blocks stay in the output.** hipify skips a block that
   the preprocessor excludes but emits it verbatim. `deviceQuery.cpp` guards a
   driver-API path with `#if CUDART_VERSION < 5000`; HIP does not define
   `CUDART_VERSION`, an undefined identifier evaluates to `0`, and the dead block
   becomes live. Defining `CUDART_VERSION=12090` for both hipify and hipcc keeps
   the CUDA 12.9 branch selection.
3. **`--skip-excluded-preprocessor-conditional-blocks`** is required for v12.9
   sources: without it, Windows-only code (`sprintf_s`) fails the parse on Linux.
4. **`--local-headers`** is required for quoted local headers. The translated
   header (`scalarProd_kernel.cuh.hip`) is written next to its input and must be
   moved into place. It does **not** translate a header reached only through
   `-I`: hipify reports `No local headers detected` and leaves the header
   unchanged, so project conversion must translate such headers as standalone
   inputs.
5. **Check the output, not only the exit status.** Two failure markers are
   checked (`[HIPIFY] error`, `Error while processing`) plus a missing or empty
   output file. Translation failures do exit non-zero, but input/config failures
   do not: `hipify-clang /tmp/missing.cu` prints
   `[HIPIFY] error: source file: ... doesn't exist` and **exits 0**. A bare
   `error:` line is **not** a failure signal: a successful translation still
   prints `error: must pass in an explicit nvptx64 gpu architecture to 'ptxas'`.
6. **`--temp-dir` does not contain every temporary file by itself.** Measured
   on ROCm 10.0.0: `--temp-dir` held the final `.hip` temp file while Clang's
   preprocessing temp file still appeared under `TMPDIR`. Set both, with
   `TMPDIR` pointing into the caller's output root.
7. **CMake CUDA compile commands can hide include paths.** Measured with CMake
   3.28.3 and CUDA 12.9: CMake emits
   `--options-file CMakeFiles/<target>.dir/includes_CUDA.rsp`; the converter
   must expand `--options-file` and `@file` arguments before extracting `-I`.

### Project conventions (not tool requirements)

8. **`--cuda-path` is always absolute.** This version also accepted a relative
   path in a minimal run, so this is a reproducibility decision, not a
   requirement.
9. **The source directory is not added to hipify's `-I` path.** Adding it did
   break the v12.9 `vectorAdd` run (`EXIT_FAILURE`/`blockDim` undeclared), but
   the same flag on a minimal two-file source succeeded, so the trigger is
   sample-specific and is not a general rule.
10. **ROCm HIP headers are not made reachable during translation.** This does
    fail, but only when the translated source actually includes
    `<hip/hip_runtime.h>`: hipify defines `__HIP_PLATFORM_NVIDIA__`, HIP selects
    `nvidia_detail/nvidia_hip_runtime_api.h`, and it references CUDA 12.x-only
    identifiers (`cudaMemPrefetchAsync_v2`) that CUDA 12.0 headers do not have —
    exit 1, no output. Keeping HIP headers off the include path and branching the
    overlay header on `__HIPCC__` avoids the situation entirely.

### CUDA 12.9 header requirements

The target environment uses real CUDA 12.9 headers (`CUDA_VERSION=12090`). The
CUDA root needs `include/`, `nvvm/libdevice/libdevice.10.bc` and `bin/`. ROCm 10's
clang 23 additionally requires `libcurand-dev-12-9` and `cuda-cccl-12-9` during
parsing. Samples that include `cuda_profiler_api.h` also need
`cuda-profiler-api-12-9`, and a math-library sample needs that library's CUDA
headers (`libcufft-dev-12-9` for `convolutionFFT2D`). A missing package stops
HIPIFY before compilation with a `'cufft.h' file not found`-style message that
looks like a translation failure but is not.

## Common helper overlay

`src/rocm10_samples_compat/overlay/rocm10_compat/helper_cuda.h` implements the
CUDA-coupled helpers on HIP with unchanged names and signatures.

**Design constraint:** the same file is parsed by hipify-clang (still CUDA, with
`__HIP_PLATFORM_NVIDIA__` defined) and compiled by hipcc (with `__HIPCC__`
defined). The header therefore has two branches:

- `#if defined(__HIPCC__)` — includes HIP and provides the real bodies.
- otherwise — declaration-only stubs so translation can proceed.

A unit test pins the function names, their arity, and the intentionally generic
`check` (a template in both branches, because a math-library sample passes
`hipfftResult`, not `hipError_t`). It does **not** prove the branches behave
identically: the parse branch has no bodies at all.

Supported surface today: `check`, `checkCudaErrors`, `getLastError`,
`getLastCudaError`, `_ConvertSMVer2Cores`, `_ConvertSMVer2ArchName`,
`gpuDeviceInit`, `gpuGetMaxGflopsDeviceId`, `findCudaDevice`,
`checkCudaCapabilities`.

Mirror the upstream include surface, not just the function surface: the real
`helper_cuda.h` includes `<helper_string.h>`, and a sample that includes only
`helper_cuda.h` still gets `checkCmdLineFlag` from it (`NV12toBGRandResize`).

Anything else must fail at C1 with a clear missing-symbol error. Extend the
overlay only together with a test and recorded evidence.

`overlay/rocm10_compat/helper_cuda_drvapi.h` is the Driver API counterpart
(`checkCudaErrors`, `getCudaAttribute<T>`, `gpuDeviceInitDRV`,
`gpuGetMaxGflopsDeviceIdDRV`, `findCudaDeviceDRV`, `findFatbinPath`). HIP has no
`hipDeviceGetCount`, `hipDevice_t` and `CUdevice` are both `int`, and
`hipDeviceAttributeClockRate` may be unsupported — the overlay tolerates that
and falls back to a clock rate of 1 rather than failing the sample.

`overlay/rocm10_compat/parse_support.h` exists only for hipify-clang's re-parse
of its own output. That re-parse runs in HIP mode, where the CUDA umbrella header
no longer supplies host libc declarations, so a sample calling `printf()` without
including `<stdio.h>` fails translation. The pipeline passes it as
`-- -include rocm10_compat/parse_support.h`; `--extra-arg` is rejected by this
hipify build. It is never compiled into a sample.

Host-only Common headers (`helper_string.h`, `helper_timer.h`, `helper_image.h`,
`exception.h`) contain no CUDA calls and are used directly from the checkout via
`-I`; they must not be duplicated into the overlay.

`src/rocm10_samples_compat/overlay/rocm10_compat/hip_profiler.h` is a second,
separate overlay header. It provides `rocm10_compat::hipProfilerStart` and
`hipProfilerStop` on top of rocTX and is pulled in by `HIP-PROFILER-ROCTX-001`
after HIPIFY, so hipify-clang never parses it; its declaration-only branch exists
for symmetry with `helper_cuda.h`. It is not part of `helper_cuda.h` on purpose —
a sample may use a profiler session without using any Common helper.

`findCudaDevice` accepts both `-device=N` and `--device=N`.

## Deterministic rules

| Rule id | Stage | Purpose |
|---|---|---|
| `PRE-HIPIFY-INCLUDE-REDIRECT` | pre-HIPIFY | route `helper_cuda.h` to the overlay |
| `HIP-CUBLAS-INCLUDE-001` | post-HIPIFY | `hipblas.h` → `hipblas/hipblas.h` (ROCm installs it in a subdirectory) |
| `HIP-HOSTMALLOC-ARITY-001` | post-HIPIFY | drop HIPIFY's redundant `0` in the four-argument `hipHostMalloc` |
| `HIP-PROFILER-ROCTX-001` | post-HIPIFY | `hipProfilerStart/Stop` → `rocm10_compat::hipProfilerStart/Stop`, which wrap `roctxProfilerResume/Pause(0)` |
| `HIP-CUDART-CB-001` | post-HIPIFY | remove the bare `CUDART_CB` token; HIP has no counterpart and Linux expands the CUDA macro to nothing |
| `HIP-BUILTIN-TYPES-001` | post-HIPIFY | `#include <builtin_types.h>` → `#include <hip/hip_vector_types.h>`; the CUDA header is CUDA-only and HIPIFY leaves it |
| `HIP-WARP-VOTE-MASK-001` | post-HIPIFY | cast the mask argument of `__any_sync`/`__all_sync`/`__ballot_sync` to `unsigned long long`; HIP's templates `static_assert` a 64-bit mask type and CUDA's is 32-bit |
| `HIP-PTX-INTRINSIC-001` | post-HIPIFY | closed table of PTX idioms with an exact HIP intrinsic; currently `asm("mov.u32 %0, %%laneid;" : "=r"(x))` → `x = __lane_id()` |
| `HIP-GRID-CONSTANT-001` | post-HIPIFY | remove the `__grid_constant__` kernel-parameter qualifier; HIP rejects the token and HIP kernel arguments are already read-only in the kernarg segment |

Rules are pure `str -> (str, changes)` functions, skip comments/strings/literals,
and must be idempotent. The pre-HIPIFY redirect fires for every P0 and P1 sample
except `vectorAddDrv`, which includes only `helper_cuda_drvapi.h`;
`HIP-PROFILER-ROCTX-001` fires for the two P0 samples that bracket their compute
with a CUDA profiler session; `HIP-CUDART-CB-001` fires once for
`simpleCudaGraphs`, `HIP-BUILTIN-TYPES-001` once for `vectorAddDrv`,
`HIP-WARP-VOTE-MASK-001` four times (three kernels) for `simpleVoteIntrinsics`,
`HIP-PTX-INTRINSIC-001` once for `inlinePTX`, `HIP-GRID-CONSTANT-001` twice for
`LargeKernelParameter`, and `HIP-CUDART-CB-001` twice more for `simpleCallback`.

### `HIP-PTX-INTRINSIC-001`

The AMD backend does not execute PTX; an `asm` block fails at C1 with "invalid
instruction". This rule is a **table, not a translator**: it rewrites only a
statement of the exact form `asm("<ptx>" : "=r"(<ident>))` whose PTX text
matches an entry after whitespace normalisation. Anything else — `asm volatile`,
multiple operands, unknown instructions — is left alone so the compiler's own
error stays visible.

One entry today: `mov.u32 %0, %%laneid;` → `<ident> = __lane_id()`. It is faithful
only where the wavefront is 32 lanes, because CUDA's `%laneid` is the lane inside
a 32-thread warp (measured `warpSize == 32` on `gfx1201`; the sample's own
`elemID % 32` reference assumes the same). Adding an entry is a compatibility
decision that needs the two contracts to match, a test, and evidence — not a
formatting change.

### `HIP-WARP-VOTE-MASK-001`

CUDA's vote intrinsics take a 32-bit mask; HIP's templates require a 64-bit mask
*type* (`static_assert(sizeof(MaskT) == 8)`), because one header serves wave32
and wave64. The rule casts the call argument, not the declaration.

It is faithful only where the wavefront is 32 lanes. Measured on the target:
`gfx1201` reports `warpSize == 32` to host and device, and HIP then truncates the
mask itself (`__hip_adjust_mask_for_wave32`), so a 32-bit mask value selects one
CUDA warp exactly. On 64-lane CDNA (`gfx9xx`) the same value leaves lanes 32-63
out of the mask and the run-time mask check rejects it — that target needs a
different rewrite. Record the measured `warpSize` with any evidence that relies
on this rule.

No build flag replaces the rule: `-DNDEBUG` disables the run-time `__hip_assert`
and not the `static_assert`.

### `HIP-PROFILER-ROCTX-001`

`hipProfilerStart` / `hipProfilerStop` are `HIP_DEPRECATED` and documented to
return `hipErrorNotSupported`; the symbols left in `libamdhip64.so` are `hip_4.2`
ABI stubs. Measured on ROCm 10.0.0 they return 801 in every situation, including
under an attached `rocprofv3`, so the result does not depend on whether a
profiler is listening. A sample that brackets its compute with these calls dies
before doing any work.

The rule rewrites a **zero-argument** call to the qualified
`rocm10_compat::hipProfilerStart/Stop` and adds
`#include "rocm10_compat/hip_profiler.h"` after the HIP runtime include. Anything
else — arguments, member or qualified calls, `hipProfilerStartExt`, comments and
strings — is left untouched, which also makes the rule idempotent.

The wrapper preserves the instrumentation contract rather than erasing it:
`roctxProfilerResume(0)` / `roctxProfilerPause(0)` pause and resume profiling for
the whole process, the same contract as `cudaProfilerStart/Stop`. Measured on
ROCm 10.0.0: both return 0 when no tool is attached and when the requested state
already holds.

**Link requirement.** The wrapper needs `librocprofiler-sdk-roctx`; samples that
use it declare `rocprofiler-sdk-roctx` in `spec.libraries`.
`libROCTX64.so` does **not** export `roctxProfilerResume/Pause` — only
`librocprofiler-sdk-roctx.so` does. Linking `-lroctx64` fails with undefined
references.

## Acceptance

- **C1**: `hipcc` build succeeds.
- **C2**: sample exits 0.
- **C3**: sample success marker **or** exit status, recorded as `c3.mode`.

Compilation alone is not support. A sample can be `hipify-direct`, `rule-fixed`,
`manual-review`, `blocked` or `unsupported`; record the actual state.

`c3.mode = "exit-status"` is a weaker claim than a verified marker and must be
reported as such. `simpleStreams` has no verification at all.

### Spec fields

A spec is the only place that knows how one sample is built, run and accepted;
anything generic belongs in the pipeline. Besides `sources`, `libraries`,
`run.args`, `run.timeout_seconds` and `c3`, two fields exist because samples
needed them:

- `run.data_dirs` — directories copied into `artifacts/<sample>/run` before the
  binary starts (`simpleTexture`, `NV12toBGRandResize` read `data/...` relative
  to the working directory). Entries must stay inside the sample; a declared
  directory that is missing stops the run instead of being skipped.
- `build.separable_compilation` — adds `-fgpu-rdc` to **both** the hipify-clang
  invocation and the hipcc command. It is needed for CDP samples, and getting it
  wrong is misleading: without it the run stops in hipify's re-parse, so the
  evidence blames the wrong stage.
- `build.module_objects` — `[{source, output}]`: each `source` is built with
  `hipcc --genco` into `<work>/modules/<output>` and copied into the run
  directory. Driver-API samples load a module image at run time; CUDA makes it
  with `nvcc -fatbin`, HIP needs a code object, and `output` is the file name the
  **sample** looks for (e.g. `vectorAdd_kernel64.fatbin`), not a format. Nothing
  is renamed or patched.
- `build.extra_flags` — extra hipcc flags, one argv token each, for a measured
  reason recorded in the spec's `notes`. Two exist today: `-fopenmp` for
  `cudaOpenMP` (ROCm's clang ships `omp.h` and `libgomp`, so no system OpenMP
  package is involved) and `-fwrapv` for `simpleOccupancy` (the sample's own
  checker evaluates `i*i` in 32-bit `int`, signed-overflow UB that the clang
  host compiler folds differently from the value it prints; g++/nvcc does not,
  so the flag restores what the CUDA build computed).
- `build.all_device_architectures` — emit one `--offload-arch` per architecture
  `rocminfo` enumerates instead of only the target. Needed by the two samples
  that launch on **every** device they find (`simpleCallback`, `cudaOpenMP`):
  with a single-architecture binary the second GPU's launch fails with
  `hipErrorInvalidKernelFile` (218) and the sample reads stale data. This is the
  same requirement as CUDA's `CMAKE_CUDA_ARCHITECTURES` list. `--arch` on the
  command line overrides it and stays single-target.

## Failure classification

- HIPIFY failure: translation stage; C1 not reached.
- Redirect miss: configuration or Common helper coverage failure; stop the run.
- Rule test failure: the rule set is unusable; stop.
- C1 failure: inspect `adapted/`, include order and HIP headers.
- C2 failure: read `run.log`; a HIP `801`/`hipErrorNotSupported` on a profiling
  call is a platform gap, not a migration bug. Route it with
  `HIP-PROFILER-ROCTX-001`; do not stub the call to a no-op, because the sample's
  own self-check still passes with instrumentation disabled, so a no-op looks
  green while measuring nothing.
- C3 failure: inspect the sample's own verification; never lower the threshold.

Measured platform-gap signatures (ROCm 10.0.0 / `gfx1201`), each with a minimal
reproduction in `docs/evidence/p1-batch-rocm10-gfx1201.md`:

| Signature | Meaning |
|---|---|
| `static assertion failed ... The mask must be a 64-bit integer` | warp-vote mask **type** is 32-bit; route with `HIP-WARP-VOTE-MASK-001` (correct on 32-lane targets, measured `warpSize == 32` on `gfx1201`) |
| `hipCreateTextureObject` returns 1 for a pitch2D resource | `pitchInBytes` is not a multiple of 256 |
| process exits -11 (SIGSEGV) right after a texture's `sizeInBytes` exceeds its allocation | linear texture described larger than the buffer; no HIP error is returned |
| `error: invalid instruction` with `<inline asm>` in the note | PTX inline asm; check `HIP-PTX-INTRINSIC-001`'s table before concluding it is unportable |
| `error: device-side kernel call/launch is not supported` | CDP; needs `-fgpu-rdc`, which the spec expresses as `build.separable_compilation` |
| `sdkFindFilePath: file <*.fatbin> not found!` | Driver API samples load a module image at run time; declare it in `build.module_objects` (`hipcc --genco`), do not look for a fatbin pipeline |
| hipify: `no matching function for call to 'printf'` | hipify's HIP-mode re-parse lost the host libc declarations; needs the `parse_support.h` forced include |
| hipify: `'cufft.h' file not found` | the CUDA math headers are not installed; this is not a translation failure |
| `error: unknown type name '__grid_constant__'` | CUDA kernel-parameter qualifier with no HIP equivalent; route with `HIP-GRID-CONSTANT-001` |
| device assert message printed, then `HSA_STATUS_ERROR_EXCEPTION` and SIGABRT (-6) | HIP aborts the process instead of returning `hipErrorAssert`; no route, record the gap |
| `use of undeclared identifier 'cudaLimitPersistingL2CacheSize'` or `'cudaCtxResetPersistingL2Cache'` | HIP has the access-policy window but no persisting-L2 limit or reset; no route |
| hipify: `'CU_DEVICE_ATTRIBUTE_..._LAYERED_LAYERS' is unsupported in 'HIP'`, then a C1 error | HIPIFY knows it cannot map the attribute and leaves it; HIP has no layered layer-count attribute (`hipDeviceGetAttribute` returns 0) |
| a sample reports failure with a message whose printed `expected` and `actual` are equal | signed-overflow UB in the sample's own host checker; verify with g++ vs clang at `-O2`, then `build.extra_flags: ["-fwrapv"]` |
| second GPU's launch returns 218 (`hipErrorInvalidKernelFile`) and results look uninitialised | the binary has no code object for that device; `build.all_device_architectures: true` |
| hipify: `use of undeclared identifier '<helper>'` inside a redirected overlay header | the helper is missing from the overlay's parse branch; add it to both branches with the contract test |

## Evidence requirements

`artifacts/<sample>/evidence.json` records: sample path, tag and commit, ROCm and
HIP versions, gfx target, hipify-clang and CUDA-header versions, include
directories, compile defines, redirects declared and matched, rule hits, C1/C2/C3,
the C3 mode and marker, artifact paths, and explicit limitations.

It also carries a normalized `case` (`CaseSpec`) and `result` (`CaseResult`).
The result records conversion/build/run stage status, each declared check, a
semantic status, verification strength and an overall status. The existing
`c1`/`c2`/`c3` fields remain unchanged for compatibility. An exit-status-only
sample reports `overall_status=passed` with
`verification_strength=exit-status-only` and
`semantic_status=not-evaluated`; it is not a semantic verification claim.

## Machine resources

Existing: RX 7900 XTX `gfx1100` 24 GB; RTX 4060 8 GB (no driver on the current
validation host, so no CUDA golden can be generated there).

Requested: RX 9070 XT `gfx1201` 16 GB; RTX 5070 Ti 16 GB. Confirm official ROCm
10.0.0 support before procurement or acceptance.

## Current status (measured)

P0 batch on the **target** environment — ROCm 10.0.0 (HIP 7.15.26333, AMD clang
23.0.0git), `gfx1201` (RX 9070 XT), real CUDA 12.9 headers (`CUDA_VERSION 12090`):

| Sample | C1 | C2 | C3 | Status |
|---|---|---|---|---|
| deviceQuery | PASS | PASS | PASS | rule-fixed |
| vectorAdd | PASS | PASS | PASS | rule-fixed |
| matrixMul | PASS | PASS | PASS (`Result = PASS`) | rule-fixed (profiler rule) |
| asyncAPI | PASS | PASS | PASS (exit status) | rule-fixed (profiler rule) |
| simpleStreams | PASS | PASS | PASS (exit status) | rule-fixed |
| scalarProd | PASS | PASS | PASS | rule-fixed |

`run-batch --batch P0_baseline` exits 0. Evidence carries no limitations: neither
the ROCm-version nor the CUDA-header deviation applies any more. See
`docs/evidence/p0-baseline-rocm10-gfx1201.md`.

The interim ROCm 7.2.4 / `gfx1100` run is archived in
`docs/evidence/p0-baseline-rocm7.2.4-gfx1100.md` and must not be quoted as a
current result.

P1 batch on the same target — nine samples with specs, all executed,
`artifacts/<sample>/evidence.json` written for each:

| Sample | C1 | C2 | C3 | Status | Blocked at |
|---|---|---|---|---|---|
| simpleAtomicIntrinsics | PASS | PASS | PASS (`completed, returned OK`) | rule-fixed | — |
| simpleVoteIntrinsics | PASS | PASS | PASS (`\tOK` ×3) | rule-fixed (`HIP-WARP-VOTE-MASK-001`: 4) | — |
| simpleTexture | PASS | PASS | PASS (`completed, returned OK`) | rule-fixed | — |
| convolutionFFT2D | PASS | FAIL | — | blocked | C2 |
| NV12toBGRandResize | PASS | FAIL | — | blocked | C2 |
| simpleCudaGraphs | PASS | PASS | PASS (exit status) | rule-fixed | — |
| inlinePTX | PASS | PASS | PASS (`Test Successful.`) | rule-fixed (`HIP-PTX-INTRINSIC-001`: 1) | — |
| cdpSimplePrint | FAIL | — | — | blocked | C1 |
| vectorAddDrv | PASS | PASS | PASS (`Result = PASS`) | rule-fixed + generated code object | — |

Both P1 batches exit 1, because a batch fails when a member is blocked; four of
six semantics samples and two of three probes pass. Three remain blocked:
`cdpSimplePrint` needs device-side launch, which HIP does not have; the other two
violate texture limits with values the sample hardcodes for a CUDA device (a
pitch2D pitch that must be a multiple of 256 bytes, a linear texture larger than
its allocation crashing instead of erroring, and a pitch2D height limit of
16384). See `docs/evidence/p1-batch-rocm10-gfx1201.md` for each reproduction.

The target's wavefront is 32 lanes (`warpSize == 32` on `gfx1201`). That is what
makes `HIP-WARP-VOTE-MASK-001` faithful here, and it must be re-measured before
any evidence that relies on the rule is extended to another architecture.

P2 batch on the same target — 20 planned members, 19 with specs and executed,
`simpleMPI` skipped (no MPI implementation or launcher on the target):

| Sample | C1 | C2 | C3 | Status |
|---|---|---|---|---|
| clock | PASS | PASS | PASS (exit status) | hipify-direct |
| cudaOpenMP | PASS | PASS | PASS (own `correctResult`) | `-fopenmp`, `-fgpu-rdc`, fat binary |
| fp16ScalarProduct | PASS | PASS | PASS (`&&&& fp16ScalarProduct PASSED`) | rule-fixed |
| simpleAssert | PASS | FAIL | — | blocked C2: device assert aborts the process |
| simpleAttributes | FAIL | — | — | blocked C1: no persisting-L2 limit or reset in HIP |
| simpleCallback | PASS | PASS | PASS (own per-workload flag) | `HIP-CUDART-CB-001`: 2, fat binary |
| simpleMultiCopy | PASS | PASS | PASS (own `test()`) | rule-fixed |
| simpleOccupancy | PASS | PASS | PASS (`Test PASSED`) | `-fwrapv` |
| simplePrintf | PASS | PASS | PASS (exit status) | rule-fixed |
| simpleTemplates | PASS | PASS | PASS (`Test Results: 0 Failures`) | rule-fixed |
| simpleZeroCopy | PASS | PASS | PASS (exit status, norm check) | rule-fixed |
| template | PASS | PASS | PASS (exit status, `compareData`) | rule-fixed |
| deviceQueryDrv | FAIL | — | — | blocked C1: layered layer-count attributes |
| topologyQuery | PASS | PASS | PASS (exit status) | rule-fixed |
| StreamPriorities | PASS | PASS | PASS (exit status) | rule-fixed |
| BlackScholes | PASS | PASS | PASS (`Test passed`) | rule-fixed |
| quasirandomGenerator | PASS | PASS | PASS (exit status, L1 norm) | rule-fixed |
| LargeKernelParameter | PASS | PASS | PASS (`Test passed!`) | `HIP-GRID-CONSTANT-001`: 2 |
| alignedTypes | PASS | PASS | PASS (`Test passed`) | rule-fixed |
| simpleMPI | — | — | — | skipped: no MPI, no launcher |

`run-batch --batch P2_remaining_basic` exits 1 (three blocked members, one
skipped). Four C3s are exit status without a self-check (`clock`, `simplePrintf`,
`topologyQuery`, `StreamPriorities`); the rest carry the sample's own comparison.
See `docs/evidence/p2-batch-rocm10-gfx1201.md`.

## Next action

P0, P1 and P2 are measured on the target, and the generic converter is a tested
developer preview. Automatic CMake configuration, response-file expansion
and output-root temporary containment are implemented and measured; the
converter still stops at source conversion. Before expanding either:

1. Decide the five remaining blockers. Three need a decision, not code:
   the two P1 texture samples need one sample-level source change each (a texture
   descriptor line; a pitch-alignment constant plus `-batch=5`), so the open
   question is policy — whether a reviewed, exact-match source adaptation is an
   allowed mechanism and where it is recorded — and `simpleMPI` needs both an MPI
   installation (a target-environment change) and a launcher in the run stage
   (`mpirun` in front of the binary), which the spec format does not model.
   `cdpSimplePrint`, `simpleAssert`, `simpleAttributes` and `deviceQueryDrv` have
   no route and stay recorded as capability gaps.
2. Exercise `convert` on real multi-target projects with generated or provided
   `compile_commands.json`; generic, stable rules should be promoted to HIPIFY.
3. The target machine is a container; see
   `docs/evidence/p0-baseline-rocm10-gfx1201.md` for the image, device
   passthrough flags and CUDA-root packages.
4. `primary_gfx_architecture()` now preserves rocminfo agent order, so
   `--arch gfx1201` is no longer required on this host, though it remains
   supported for explicit selection.
