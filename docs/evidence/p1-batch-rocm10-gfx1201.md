# P1 Batch Evidence — ROCm 10.0.0 / gfx1201

Status: **target environment**, first run of the P1 batches
(`P1_semantics_and_business`, `P1_probes`). This document records what was
measured; it is not a support claim beyond the samples listed.

## Environment

| Item | Value |
|---|---|
| CUDA Samples | `v12.9` @ `cab7c66b4fcf35b09ea8fbc4c3c1a9272e92d997` (verified, clean) |
| ROCm detected | `10.0.0` |
| HIP | `7.15.26333-0000000`, AMD clang `23.0.0git` |
| GPU | AMD Radeon RX 9070 XT, `gfx1201`, 16 GB (iGPU `gfx1036` also enumerated) |
| Wavefront size | **32 lanes**, measured: `warpSize` and `hipDeviceProp_t::warpSize` both report 32 on `gfx1201` |
| Texture properties | `texturePitchAlignment = 256`, `textureAlignment = 256`, `maxTexture1DLinear = 2147483647`, `maxTexture2DLinear = {16384, 16384, 262144}` |
| CUDA headers used by HIPIFY | 12.9 (`CUDA_VERSION 12090`) |
| hipcc flags | `-O3 -std=c++17 --offload-arch=gfx1201 -DCUDART_VERSION=12090` (plus `-fgpu-rdc` where a spec asks for it) |
| Container | `mark/ubuntu:24.04-rocm10`, same image and device passthrough as the P0 run |

**Environment addition made by this batch:** the container had no CUDA math
library packages, so `hipify-clang` could not parse any cuFFT source
(`'cufft.h' file not found`). `libcufft-12-9` and `libcufft-dev-12-9`
(11.4.1.4-1, from the NVIDIA CUDA 12.9 ubuntu2404 repository) were installed.
This is the same class of toolkit-completeness requirement recorded for the P0
run (`libcurand-dev`, `cuda-cccl`, `cuda-profiler-api`): missing CUDA headers
fail the parse, which looks like a translation failure but is not one.

## Result matrix

| Sample | Batch | C1 | C2 | C3 | Status | Blocked at |
|---|---|---|---|---|---|---|
| simpleAtomicIntrinsics | semantics | PASS | PASS | PASS (`completed, returned OK`) | rule-fixed | — |
| simpleVoteIntrinsics | semantics | PASS | PASS | PASS (`\tOK` ×3) | rule-fixed (`HIP-WARP-VOTE-MASK-001`: 4) | — |
| simpleTexture | semantics | PASS | PASS | PASS (`completed, returned OK`) | rule-fixed | — |
| convolutionFFT2D | semantics | PASS | FAIL | — | blocked | C2 |
| NV12toBGRandResize | semantics | PASS | FAIL | — | blocked | C2 |
| simpleCudaGraphs | semantics | PASS | PASS | PASS (exit status only) | rule-fixed | — |
| inlinePTX | probes | PASS | PASS | PASS (`Test Successful.`) | rule-fixed (`HIP-PTX-INTRINSIC-001`: 1) | — |
| cdpSimplePrint | probes | FAIL | — | — | blocked | C1 |
| vectorAddDrv | probes | PASS | PASS | PASS (`Result = PASS`) | rule-fixed + generated code object | — |

`run-batch --batch P0_baseline` exits 0. `P1_semantics_and_business` and
`P1_probes` both exit 1, because a batch fails when a member is blocked — four
of six in the semantics batch pass, two of three probes pass. `P0_baseline` was
re-run after every change in this batch and still exits 0 with all six samples
at C3.

Six samples reach C3, and each C3 is the sample's own check:
`simpleAtomicIntrinsics` compares 11 atomic results against a CPU reference,
`simpleVoteIntrinsics` runs three vote tests that must each print `\tOK`,
`simpleTexture` compares the rotated image with `data/ref_rotated.pgm` through
`compareData`, `inlinePTX` compares 1000 lane ids against `elemID % 32`,
`vectorAddDrv` compares every element of the result, and `simpleCudaGraphs` has
no self-check at all (its C3 is exit status and is recorded as such).

## What each C3 actually proves

| Sample | C3 basis | What it does *not* prove |
|---|---|---|
| simpleAtomicIntrinsics | the sample's own comparison of 11 atomic results against a CPU reference | — |
| simpleVoteIntrinsics | three vote tests, each must print `\tOK` | the values are only pass/fail, not compared numerically |
| simpleTexture | `compareData` against `data/ref_rotated.pgm` | — |
| simpleCudaGraphs | exit status only | see below |

`simpleCudaGraphs` has no verification to match: `main` returns `EXIT_SUCCESS`
unconditionally, the kernels are a demonstration reduction, and the only output
is printed text. The reduction itself is sound — `reduce` writes 512 per-block
partials into `outputVec`, `reduceFinal<<<1,512>>>` sums those into `result`, and
the host callback prints it — and the printed value is the correct total for this
input (`init_input` fills `(rand() & 0xFF) / RAND_MAX`, so the sum over 2^24
elements is ≈ 1; measured `0.996214` six times per graph flavour). But no
comparison against that expectation exists in the sample, so matching the number
would be this project inventing a threshold, not recording the sample's verdict.

What exit 0 does prove here is not nothing: every `checkCudaErrors` on the graph
API path succeeded, `cudaStreamBeginCapture`/`cudaStreamEndCapture` produced a
7-node graph, both graph flavours were instantiated, cloned and launched three
times each, `cudaLaunchHostFunc` fired each time, and the process ended normally.

Options, if a stronger claim is wanted: a `marker` on
`Host callback final reduced sum` (proves the capture → instantiate → launch →
host-node path executed end to end, still says nothing about the value), a
cross-check that both graph flavours print the same reduced sum (a comparison the
sample does not make), or a numeric golden with a tolerance (needs a reference
and is the `convert`/golden work this repository has not built).

`NV12toBGRandResize` has the same shape of problem: no comparison anywhere, so
even when its textures are accepted the ceiling is exit status.

## Findings that stopped samples

Each finding is a minimal reproduction meeting the project rule: no sample was
edited, and no acceptance level was lowered. Finding 1 was a C1 blocker in the
first run and is now fixed by a deterministic rule. The remaining five still
block their samples, but they are not the same kind of problem — what each one
would need is different, and this is the decision the findings are written for:

| Finding | State after this batch |
|---|---|
| 2 · NV12toBGRandResize | still blocked: needs one constant in sample source (pitch alignment) + `-batch=5` in `run.args`; would then be exit status only, no self-check |
| 3 · convolutionFFT2D | still blocked: needs one line in sample source (texture descriptor); would then be the sample's own `Test passed` |
| 4 · inlinePTX | **resolved** by `HIP-PTX-INTRINSIC-001`; C3 on the sample's own `Test Successful.` |
| 5 · cdpSimplePrint | still blocked; nothing available: device-side launch has no HIP equivalent |
| 6 · vectorAddDrv | **resolved** by `build.module_objects`; C3 on the sample's own `Result = PASS` |

### 1. Warp vote intrinsics: HIP requires a 64-bit mask type (fixed by rule)

Sample: `simpleVoteIntrinsics`. This was recorded as a C1 blocker in the first
run of this batch and is now at C3; the finding is kept because it is the reason
`HIP-WARP-VOTE-MASK-001` exists.

CUDA's `__any_sync`/`__all_sync` take a 32-bit mask, and the sample declares one
(`simpleVote_kernel.cuh:43/54/66`). HIP implements the intrinsics as templates
and rejects a 32-bit mask at compile time:

```text
/opt/rocm/core-10.0/include/hip/amd_detail/amd_warp_sync_functions.h:205:62:
error: static assertion failed due to requirement 'sizeof(int) == 8':
  The mask must be a 64-bit integer. Implicitly promoting a smaller integer is
  almost always an error.

./simpleVote_kernel.cuh:46:18: note: in instantiation of function template
  specialization '__any_sync<int>' requested here
   46 |     result[tx] = __any_sync(mask, input[tx]);
```

Four call sites over three kernels, instantiated for `int` and `unsigned int`,
produce six errors. This is a property of the argument's *type*, so no build flag
avoids it: `-DNDEBUG` disables the run-time `__hip_assert` mask check and leaves
the `static_assert` in place.

**The wavefront is 32 lanes on this target**, not 64: `warpSize` and
`hipDeviceProp_t::warpSize` both report 32 on `gfx1201`, and HIP truncates the
mask itself on such a target (`__hip_adjust_mask_for_wave32`:
`if (warpSize == 32) MASK &= 0xFFFFFFFF`). So a 32-bit mask value in a 64-bit
mask selects exactly one CUDA warp's lanes, and the semantics match CUDA.

Measured, in `/tmp` copies of the sample (the pinned checkout is untouched):

| Variant | Change | Result |
|---|---|---|
| widen the declarations | `int mask = 0xffffffff;` → `unsigned long long mask = 0xffffffffull;` (3 sites) | C1 passes, all three tests `OK`, exit 0 |
| cast at the call sites | `__any_sync((unsigned long long)mask, ...)` (4 sites) | C1 passes, all three tests `OK`, exit 0 |

The call-site form is what `HIP-WARP-VOTE-MASK-001` implements, because the
declaration is ordinary CUDA code that may feed other uses.

**Precondition, and the earlier wrong reading.** An interim note in this
repository claimed the failure was a 64-lane-wave semantic gap and that a
"half-wave emulation" forced include was needed. Both were wrong: the wave is 32
lanes here and the type cast is sufficient. The half-wave experiment did pass,
but it is unnecessary and is not shipped. The precondition matters for other
targets: on a 64-lane wave (CDNA, `gfx9xx`) a 32-bit mask value leaves lanes 32-63
out of the mask, the run-time mask check rejects it, and this rule is **not**
equivalent to CUDA.

### 2. `NV12toBGRandResize`: two pitch2D limits, both reported as device properties

Sample: `NV12toBGRandResize` (C2).

```text
TEST#1:
HIP error at nv12_resize.cu:101 code=1(hipErrorInvalidValue)
  "hipCreateTextureObject(&texLuma, &resDesc, &texDesc, NULL)"
```

**Limit 1 — pitch.** The sample aligns its texture pitch to 32 bytes
(`resize_convert_main.cpp:445`, with the sample's own comment "Resize function
needs the pitch of image buffer to be 32 alignment"), which leaves 1920 for a
1920-wide image. On `gfx1201` the pitch must be a multiple of
`texturePitchAlignment = 256`. Measured with a pitch2D resource at
`width = 1920`, `height = 1620`:

| pitch | pitch % 256 | `uchar` | `uchar2` | `float` | `float2` |
|---:|---:|---|---|---|---|
| 1792 | 0 | — | — | — | — |
| 1920 | 128 | error 1 | error 1 | error 1 | error 1 |
| 1936 / 1984 / 2016 | 144 / 192 / 224 | error 1 | | | |
| 2048 | 0 | success | success | success | success |
| 2064 / 2112 / 2176 | 16 / 64 / 192 | error 1 | | | |
| 2304 / 2560 / 3840 | 0 | success | | | |

The rule is `pitchInBytes % texturePitchAlignment == 0` for every channel width;
the *width* need not be aligned (2048 pitch with 1920 width works).
`hipMallocPitch` already returns an aligned pitch, so a caller that uses it is
unaffected. Two further observations from the same probe: HIP accepts a pitch
*smaller* than the width (1792 with width 1920 succeeds), and it accepts an
under-sized pitch — the validation is not symmetric.

**Limit 2 — height.** With the pitch corrected the sample still fails, and the
reason is a second property: `maxTexture2DLinear[1] = 16384`. Measured boundary
(`pitch = 2048`, channel independent): height 16384 succeeds, 16385 fails.

The sample's arithmetic against that limit, at its default `-batch=24`
(`resize_convert_main.cpp:462`):

| Texture | Height expression | batch 24 (default) | batch 10 | batch 5 |
|---|---|---:|---:|---:|
| `resizeNV12Batch` luma/chroma | `ceil(1080*1.5) * batch = 1620 * batch` | 38,880 ✗ | 16,200 ✓ | 8,100 ✓ |
| `bgr_resize` 3-plane | `batch * 3 * 1080` | 77,760 ✗ | 32,400 ✗ | 16,200 ✓ |

So the default configuration does not fit this GPU's texture limits at all, and
`batch` has to be ≤ 5 for both textures.

**Experiment (not shipped):** in a `/tmp` copy, `ctx_alignment = 32` → `256`
plus the sample's documented command line with `-batch=5` makes the sample run
to completion: both tests report timings and it exits 0. It has **no
self-check** of any kind (no comparison, no PASS marker), so even then the
strongest claim would be C3 by exit status.

The pitch value is a context field reused by the allocation, the `cudaMemcpy2D`
stride and every kernel, so the alignment is not a local rewrite a text rule can
make safely; the batch can be set through `run.args` without touching the sample.

### 3. A linear texture larger than its allocation crashes the process

Sample: `convolutionFFT2D` (C2).

The cuFFT path works: the first of the sample's three tests completes and matches
its CPU reference.

```text
Testing built-in R2C / C2R FFT-based convolution
...comparing the results: rel L2 = 8.446429E-08 (max delta = 5.526040E-07)
L2norm Error OK
```

The second test dies with SIGSEGV immediately after `hipfftExecC2C` returns,
inside `spPostprocess2D`, at the linear texture creation:

```text
texRes.res.linear.sizeInBytes = sizeof(fComplex) * DY * (DX + padding)
                              = 8 * 2048 * 1040 = 17,039,360
underlying allocation         = hipMalloc(2048 * 1024 * 8) = 16,777,216
```

Minimal reproduction (`gfx1201`, `hipResourceTypeLinear`, `float2` channel):

| allocation | `sizeInBytes` | result |
|---:|---:|---|
| 16,777,216 | 16,777,216 | `hipSuccess` |
| 16,777,216 | 16,777,217 | **SIGSEGV** |
| 17,039,360 | 17,039,360 | `hipSuccess` |
| 16,777,216 | 17,039,360 | **SIGSEGV** |
| 33,554,432 | 17,039,360 | `hipSuccess` |

Two properties of the crash: it is a host-side `SIGSEGV` inside
`hipCreateTextureObject` (no kernel runs), and it happens for a described size
**one byte** above the allocation, where `hipErrorInvalidValue` would be the
useful answer.

The sample's descriptor is simply wrong — its kernel never reads past
`DY*DX - 1` elements (`srcOffset` is the batch index and is always 0 here, so
the largest index is `(DY-1)*DX + (DX-1)`) — but CUDA does not validate the
descriptor, so the CUDA build runs. HIP validates it by dereferencing, so the
same source crashes.

The crash also costs the whole log: stdout is block-buffered when redirected, so
`artifacts/convolutionFFT2D/run.log` holds 1 byte. Re-running the built binary
under `stdbuf -oL` shows how far it got, and is what the rest of this finding is
based on.

**Experiment (not shipped):** in a `/tmp` copy of the adapted sources, changing
`sizeInBytes = sizeof(fComplex) * DY * (DX + padding)` to
`sizeof(fComplex) * DY * DX` in `spPostprocess2D`/`spPreprocess2D` makes all
three tests pass numerically and the sample print its own marker:

```text
rel L2 = 8.446429E-08 ... L2norm Error OK     (test 0, hipFFT)
rel L2 = 8.286204E-08 ... L2norm Error OK     (test 1, custom kernels)
rel L2 = 8.300793E-08 ... L2norm Error OK     (test 2, fused kernels)
Test Summary: 0 errors
Test passed
```

So hipFFT and the sample's own FFT kernels are correct on this target; the only
thing between the sample and C3 is the over-described texture plus HIP's crash
in place of an error.

### 4. Inline PTX: one instruction, with an exact HIP equivalent (fixed by rule)

Sample: `inlinePTX`. Was a C1 blocker; `HIP-PTX-INTRINSIC-001` now rewrites the
one idiom and the sample reaches C3 on its own `Test Successful.`

```text
inlinePTX.cu:50:13: error: invalid instruction
   50 |         asm("mov.u32 %0, %%laneid;" : "=r"(laneid));
<inline asm>:1:2: note: instantiated into assembly here
    1 |         mov.u32 s2, %laneid;
```

HIPIFY leaves the assembly block alone and the AMD backend rejects it. The
sample contains **exactly one** inline-asm statement, the whole file is 100 lines,
and it asks for the lane id inside the warp — which HIP exposes directly:

```c
unsigned int laneid;
asm("mov.u32 %0, %%laneid;" : "=r"(laneid));   // CUDA
laneid = __lane_id();                          // HIP equivalent
```

The sample's CPU reference is `elemID % 32`, so the substitution is faithful only
on a 32-lane wavefront — the same precondition as `HIP-WARP-VOTE-MASK-001`, and
satisfied on `gfx1201`.

`HIP-PTX-INTRINSIC-001` implements this as a closed table of exact-statement
idioms (one entry today): only `asm("<ptx>" : "=r"(<ident>))` with a known PTX
string is rewritten, so any other assembly — including `asm volatile`, multiple
operands and unknown instructions — still stops at C1 with the compiler's own
message. Arbitrary PTX remains unsupported and this finding says nothing about
it.

### 5. Device-side kernel launch is not supported

Sample: `cdpSimplePrint` (C1).

```text
cdpSimplePrint.cu:93:15: error: device-side kernel call/launch is not supported
```

Confirmed with a three-line reproduction — a `__global__` function that launches
another `__global__` — which fails identically with `-fgpu-rdc`:

```c
__global__ void child(int *p) { *p = 1; }
__global__ void parent(int *p) { if (threadIdx.x == 0) child<<<1, 1>>>(p); }
```
```text
c.cu:3:61: error: device-side kernel call/launch is not supported
```

The error comes from the compiler, not from a missing flag, and it is reported
while compiling for the **host**, so no build option turns it on. This is the one
P1 blocker with no migration route: HIP has no device-side launch, and rewriting
the sample to avoid it would delete the sample's entire subject.

Note that the sample needs separable compilation, which the spec now expresses
(`build.separable_compilation`), so `-fgpu-rdc` reaches both hipify-clang and
hipcc; without it the run stopped earlier, in hipify's re-parse, and the evidence
would have pointed at the wrong stage.

### 6. The Driver API path needs a module image the build does not produce (fixed by a build step)

Sample: `vectorAddDrv`. Was a C2 blocker; `build.module_objects` now produces the
code object and the sample reaches C3 on its own `Result = PASS`.

C1 passes: the driver-API calls map, the driver helper overlay supplies
`findCudaDeviceDRV`/`findFatbinPath`, and `HIP-BUILTIN-TYPES-001` maps
`<builtin_types.h>`. The run then stops on the module file:

```text
Vector Addition (Driver API)
> Using HIP Device [0]: AMD Radeon RX 9070 XT

error: sdkFindFilePath: file <vectorAdd_kernel64.fatbin> not found!
```

The upstream build produces that file with `nvcc -fatbin` and the sample reads it
into memory before `cuModuleLoadData`. hipify maps that call to
`hipModuleLoadData`, which loads a **code object** — so the format is not the
obstacle: the filename is only a string, and the bytes are what the runtime
parses. hipcc can produce such an image with `--genco`.

So this sample needs a **build step**, not a source edit. The spec declares it:

```json
"build": {
  "module_objects": [
    {"source": "vectorAdd_kernel.cu", "output": "vectorAdd_kernel64.fatbin"}
  ]
}
```

and the pipeline runs, for each entry, before the run stage:

```bash
hipcc -O3 --offload-arch=gfx1201 --genco -I <Common> -I <overlay> -I <adapted> \
      vectorAdd_kernel.cu -o <work>/modules/vectorAdd_kernel64.fatbin
```

then copies the object into the run directory, which is where the sample resolves
it from. The sample source is unchanged; `output` is the name the sample looks
for, not a format. Measured result:

```text
> findModulePath found file at <./vectorAdd_kernel64.fatbin>
> initCUDA loading module: <./vectorAdd_kernel64.fatbin>
Result = PASS
```

## Migration-side changes made by this batch

Every change below is a deterministic, tested transformation or a spec
capability; none of them edits a CUDA sample.

| Change | Why it was needed | Test |
|---|---|---|
| `overlay/rocm10_compat/parse_support.h` forced into hipify via `-- -include` | hipify-clang re-parses its own output in HIP mode, where the CUDA umbrella header no longer supplies host libc declarations; `simpleCudaGraphs` calls `printf()` without including `<stdio.h>` and CUDA's `crt/common_functions.h` normally provides it | `tests/test_hipify.py` |
| Rule `HIP-CUDART-CB-001` | HIP has no `CUDART_CB` counterpart; on the Linux target the CUDA macro expands to nothing, so the token is removed | `tests/test_rules.py` |
| Rule `HIP-BUILTIN-TYPES-001` | `<builtin_types.h>` is CUDA-only and HIPIFY leaves it; mapped to `<hip/hip_vector_types.h>` | `tests/test_rules.py` |
| Rule `HIP-WARP-VOTE-MASK-001` | HIP requires a 64-bit mask type for `__any_sync`/`__all_sync`/`__ballot_sync`; the call argument is cast to `unsigned long long`. Faithful on 32-lane targets (measured `warpSize == 32` on `gfx1201`); **not** faithful on 64-lane CDNA | `tests/test_rules.py` |
| Rule `HIP-PTX-INTRINSIC-001` | the AMD backend does not execute PTX; `mov.u32 %0, %%laneid;` maps to `__lane_id()`. Closed table of exact-statement idioms, one entry; faithful on 32-lane targets | `tests/test_rules.py` |
| Spec `build.module_objects` | Driver-API samples load a module image at run time; the pipeline builds it with `hipcc --genco` and places it in the run directory under the name the sample looks for | `tests/test_spec.py`, `tests/test_pipeline_run.py` |
| Overlay `helper_cuda_drvapi.h` (was declared but did not exist) | `vectorAddDrv` includes it; HIPIFY drops its definitions | `tests/test_spec.py` overlay contract |
| Overlay `helper_cuda.h`: `#include <helper_string.h>` in both branches | the real header includes it; `NV12toBGRandResize` gets `checkCmdLineFlag` only through it | `tests/test_spec.py` |
| Overlay `helper_cuda.h`: `check()` is a template + hipFFT error-name overloads | upstream `check()` is generic; `convolutionFFT2D` passes `hipfftResult` | `tests/test_spec.py` |
| Spec `run.data_dirs` | samples that read `data/...` run from a dedicated run directory | `tests/test_pipeline_run.py` |
| Spec `build.separable_compilation` | `-fgpu-rdc` must reach hipify-clang and hipcc for CDP samples | `tests/test_spec.py` |
| Redirect defaults are optional; a header that survives rewriting is a wiring failure | `vectorAddDrv` includes no `helper_cuda.h`, and requiring every declared redirect to match failed a correct sample | `tests/test_redirects.py` |

Suite: 167 tests, 166 pass. The single error is
`test_cuda_12_9_official_syntax`, which reads headers from
`/home/mark/cuda-12.9/include`; on this host the CUDA 12.9 root is
`/usr/local/cuda-12.9`, so the test cannot run here. It failed before this batch
as well and is unrelated to it.

## What this batch does not claim

- No support claim for the 173 samples outside P0 and P1.
- No C3 for `convolutionFFT2D`, `NV12toBGRandResize` or `cdpSimplePrint`.
- No claim that `HIP-WARP-VOTE-MASK-001` is correct on a 64-lane wavefront. It is
  measured on `gfx1201` only, where `warpSize == 32`.
- No claim that a fixed `NV12toBGRandResize` or `convolutionFFT2D` would be C3 by
  itself: the experiments show they *run*, and that is exit status, not a check.
  `convolutionFFT2D` does print its own `Test passed`, which is a real marker.
- No claim about Windows behaviour for `HIP-CUDART-CB-001`, which is faithful on
  Linux only.
