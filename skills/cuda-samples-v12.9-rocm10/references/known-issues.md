# Known issues and candidate adaptations

Chinese counterpart: [known-issues.zh-CN.md](known-issues.zh-CN.md). This file is authoritative; change both together.

Entries are facts measured on ROCm 10.0.0 / `gfx1201` (HIP 7.15, clang 23,
CUDA 12.9 headers). The **candidate rules** below were prototyped and measured
but are **not implemented** in this repository, and the samples they unblock
have no spec. To implement one, follow `docs/handoff.md` §4 and the "Recording
a fix" section of `SKILL.md`. These measurements are not re-run and are not a
support claim.

Several candidates are also fixed inside the locally built HIPIFY (see
`docs/handoff.md` §10): the cuBLAS/hipSPARSE/hipSOLVER include, hipHostMalloc
arity and `builtin_types.h` entries need no rule if that HIPIFY is used.

## Entry template

```text
### <title>
Status:       candidate rule | no route | spec-level
Signature:    exact error text / exit status
Reproduction: minimal CUDA construct
Analysis:     what HIP/ROCm does and why
Mechanism:    overlay | redirect | rule | spec capability | none
Files/tests:  paths
Verify:       command
Precondition: hardware/ROCm facts the fix relies on
```

## Candidate rules (not implemented)

### HIP-PROFILER-ROCTX-001
- Samples: `matrixMul`, `asyncAPI` (no spec).
- Signature: run stops with HIP error `801` (`hipErrorNotSupported`) at
  `hipProfilerStart()`.
- Analysis: `hipProfilerStart/Stop` are `HIP_DEPRECATED` stubs (`hip_4.2` ABI) and
  return 801 unconditionally on ROCm 10.0.0, also under an attached `rocprofv3`.
  With a shim returning success, both samples pass their own checks, so 801 was
  the only blocker.
- Mechanism that worked: rewrite zero-argument `hipProfilerStart()/Stop()` to
  `rocm10_compat::hipProfilerStart/Stop`, an overlay header wrapping
  `roctxProfilerResume(0)` / `roctxProfilerPause(0)` (same process-wide
  pause/resume contract as `cudaProfilerStart/Stop`; both return 0 with no tool
  attached). Add `#include "rocm10_compat/hip_profiler.h"` after the HIP runtime
  include. Leave calls with arguments, member/qualified calls, `hipProfilerStartExt`,
  comments and strings alone.
- Link: `librocprofiler-sdk-roctx` (`libROCTX64.so` does **not** export
  `roctxProfilerResume/Pause`; `-lroctx64` gives undefined references). Samples
  declared `rocprofiler-sdk-roctx` in `spec.libraries`.
- Rejected: a no-op stub — the self-check passes with instrumentation disabled, so
  it would report PASS while measuring nothing.

### HIP-WARP-VOTE-MASK-001
- Sample: `simpleVoteIntrinsics`.
- Signature: `static assertion failed ... The mask must be a 64-bit integer`.
- Analysis: HIP's `__any_sync/__all_sync/__ballot_sync` templates require a 64-bit
  mask *type* (one header serves wave32 and wave64); CUDA's is 32-bit.
- Mechanism: cast the mask argument (not the declaration) to `unsigned long long`.
- Precondition: 32-lane wavefront. `gfx1201` reports `warpSize == 32`; HIP
  truncates the mask (`__hip_adjust_mask_for_wave32`). On 64-lane CDNA (`gfx9xx`)
  the same value leaves lanes 32-63 out and the run-time check rejects it — needs
  a different rewrite. `-DNDEBUG` does not remove the `static_assert`.

### HIP-GRID-CONSTANT-001
- Sample: `LargeKernelParameter`.
- Signature: `error: unknown type name '__grid_constant__'`.
- Analysis: HIP has no such qualifier; kernel arguments are already read-only in
  the kernarg segment.
- Mechanism: remove the qualifier token from kernel parameters.

### HIP-CUDART-CB-001
- Samples: `simpleCudaGraphs` (1 hit), `simpleCallback` (2 hits; also needed
  `build.all_device_architectures`).
- Signature: HIPIFY leaves `CUDART_CB`, HIP has no counterpart.
- Mechanism: remove the bare `CUDART_CB` token (Linux expands the CUDA macro to
  nothing). Keep prefixed identifiers and qualified names.

### HIP-BUILTIN-TYPES-001
- Sample: `vectorAddDrv` (also needs `build.module_objects`).
- Signature: `#include <builtin_types.h>` left by HIPIFY; CUDA-only header.
- Mechanism: rewrite to `#include <hip/hip_vector_types.h>`.

### HIP-CUBLAS-INCLUDE-001
- Signature: `hipblas.h` not found; ROCm installs it as `hipblas/hipblas.h`.
- Mechanism: rewrite `#include <hipblas.h>` (and the quoted form) to
  `hipblas/hipblas.h`. Reported a `hipblas` library requirement.
- Related unimplemented work: equivalent rules for hipsolver and
  hipsparse, and `rocm10GetErrorName` overloads for `hipblasStatus_t`,
  `hipsparseStatus_t` and `hiprandStatus_t` in the overlay.

### HIP-HOSTMALLOC-ARITY-001
- Signature: HIPIFY emits a redundant `0` in the four-argument `hipHostMalloc`.
- Mechanism: drop the redundant `0`; keep other arities.

## No route (capability gaps, not mapping gaps)

| Sample | Signature | Reason |
|---|---|---|
| `cdpSimplePrint` | `error: device-side kernel call/launch is not supported` (even with `-fgpu-rdc`, expressed as `build.separable_compilation`) | HIP has no device-side launch |
| `simpleAssert` | assert message, then `HSA_STATUS_ERROR_EXCEPTION`, SIGABRT (-6) | HIP aborts the process instead of returning `hipErrorAssert` |
| `simpleAttributes` | `use of undeclared identifier 'cudaLimitPersistingL2CacheSize'` / `'cudaCtxResetPersistingL2Cache'` | HIP has the access-policy window but no persisting-L2 limit/reset (device reports 8 MB) |
| `deviceQueryDrv` | hipify: `'CU_DEVICE_ATTRIBUTE_..._LAYERED_LAYERS' is unsupported in 'HIP'`, then C1 error | layer-count attributes exist only in `hipDeviceProp_t`; `hipDeviceGetAttribute` returns 0 |

## Blocked by device limits in the sample (policy decision needed)

Both need a *sample-level* source change, which the no-patch rule does not allow
without an explicit decision on mechanism.

| Sample | Signature | Cause |
|---|---|---|
| `convolutionFFT2D` | process exits -11 (SIGSEGV) after a texture's `sizeInBytes` exceeds its allocation | texture descriptor describes a linear texture larger than its buffer; HIP crashes instead of returning an error (also needs `libcufft-dev-12-9` headers for HIPIFY) |
| `NV12toBGRandResize` | `hipCreateTextureObject` returns 1 for pitch2D | `pitchInBytes` not a multiple of `texturePitchAlignment = 256`; `maxTexture2DLinear` height `16384` also exceeded; values hard-coded for a CUDA device (needs a pitch-alignment constant and `-batch=5`) |

## Environment facts that cost time

- `primary_gfx_architecture()` preserves `rocminfo` agent order: the discrete
  `gfx1201` is selected before the iGPU (`gfx1036`).
- The CUDA 12.9 root on the target is `/usr/local/cuda-12.9`; tests that assume
  another path will not run there.
- `simpleOccupancy`: `-fwrapv` (see `SKILL.md`). `cudaOpenMP`: `-fopenmp`
  (ROCm clang ships `omp.h` and `libgomp`). `simpleMPI`: OpenMPI 4.1.6, `mpicxx`,
  `mpirun -np 2`.
- `inlinePTX` only converts because of `HIP-PTX-INTRINSIC-001`; any other PTX
  stops at C1.
