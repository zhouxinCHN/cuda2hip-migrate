# P2 Batch Evidence — ROCm 10.0.0 / gfx1201

Status: **target environment**, first run of `P2_remaining_basic`. This document
records what was measured; it is not a support claim beyond the samples listed.

## Environment

| Item | Value |
|---|---|
| CUDA Samples | `v12.9` @ `cab7c66b4fcf35b09ea8fbc4c3c1a9272e92d997` (verified, clean) |
| ROCm detected | `10.0.0` |
| HIP | `7.15.26333-0000000`, AMD clang `23.0.0git` |
| GPU | AMD Radeon RX 9070 XT, `gfx1201`, 16 GB; iGPU `gfx1036` also enumerated as device 1 |
| Wavefront size | 32 lanes (measured in P1, unchanged) |
| CUDA headers used by HIPIFY | 12.9 (`CUDA_VERSION 12090`) |
| hipcc flags | `-O3 -std=c++17 --offload-arch=gfx1201 -DCUDART_VERSION=12090`, plus `-fgpu-rdc` and `-fopenmp` where a spec asks for it |
| Container | `mark/ubuntu:24.04-rocm10`, same image and device passthrough as P0/P1 |

No package was installed for this batch. OpenMP comes from ROCm's own clang
(`/opt/rocm/core-10.0/lib/llvm/lib/libgomp.so`, `.../clang/23/include/omp.h`),
so `-fopenmp` works without a system OpenMP package. MPI is **not** present (see
`simpleMPI` below).

## Result matrix

`run-batch --batch P2_remaining_basic` runs 19 of the batch's 20 members and
exits 1: `simpleMPI` has no spec and is skipped with a message, and three members
are blocked. Sixteen samples reach C3.

| Sample | C1 | C2 | C3 | C3 basis | Status |
|---|---|---|---|---|---|
| clock | PASS | PASS | PASS | exit status only | hipify-direct |
| cudaOpenMP | PASS | PASS | PASS | the sample's own `correctResult()` (`data[i] == i + b`) | rule-fixed; `-fopenmp`, `-fgpu-rdc`, fat binary |
| fp16ScalarProduct | PASS | PASS | PASS | `&&&& fp16ScalarProduct PASSED` (difference < 1e-5) | rule-fixed |
| simpleAssert | PASS | FAIL | — | — | blocked at C2 (device assert aborts the process) |
| simpleAttributes | FAIL | — | — | — | blocked at C1 (two L2-persistence calls have no HIP counterpart) |
| simpleCallback | PASS | PASS | PASS | the sample's own per-workload `success` flag | rule-fixed (`HIP-CUDART-CB-001`: 2); fat binary |
| simpleMultiCopy | PASS | PASS | PASS | the sample's own `test()` (`h_data_out[j][i] == 1`) | rule-fixed |
| simpleOccupancy | PASS | PASS | PASS | `Test PASSED` | rule-fixed; needs `-fwrapv` |
| simplePrintf | PASS | PASS | PASS | exit status only | rule-fixed |
| simpleTemplates | PASS | PASS | PASS | `Test Results: 0 Failures` | rule-fixed |
| simpleZeroCopy | PASS | PASS | PASS | exit status only (`errorNorm / refNorm < 1e-6`) | rule-fixed |
| template | PASS | PASS | PASS | exit status only (`compareData` against a CPU reference) | rule-fixed |
| deviceQueryDrv | FAIL | — | — | — | blocked at C1 (two layered-texture attributes unsupported) |
| topologyQuery | PASS | PASS | PASS | exit status only | rule-fixed |
| StreamPriorities | PASS | PASS | PASS | exit status only | rule-fixed |
| BlackScholes | PASS | PASS | PASS | `Test passed` (`L1norm <= 1e-6`) | rule-fixed |
| quasirandomGenerator | PASS | PASS | PASS | exit status only (`L1norm < 1e-6`, checked twice) | rule-fixed |
| LargeKernelParameter | PASS | PASS | PASS | `Test passed!` (two exact-sum checks) | rule-fixed (`HIP-GRID-CONSTANT-001`: 2) |
| alignedTypes | PASS | PASS | PASS | `Test passed` (failure count 0) | rule-fixed |
| simpleMPI | — | — | — | — | **skipped**: no MPI on the target, so no spec |

`P0_baseline`, `P1_semantics_and_business` and `P1_probes` were re-run after every
change in this batch and reproduce their recorded results exactly (P0 exits 0
with six C3; both P1 batches still exit 1 on their recorded blockers).

## What each C3 actually proves

Twelve samples carry a marker or an exit status backed by the sample's **own**
comparison:

| Sample | The comparison behind C3 |
|---|---|
| cudaOpenMP | every element of the OpenMP/GPU result must equal `i + b` |
| fp16ScalarProduct | intrinsics result within 1e-5 of the native-operator result |
| simpleCallback | every workload's first eight results equal `i + id + 1` |
| simpleMultiCopy | every output element of all four streams equals 1 |
| simpleOccupancy | six vector-type kernels compared element by element |
| simpleTemplates | shared-memory reduction compared with the CPU result, twice |
| simpleZeroCopy | `errorNorm / refNorm < 1e-6` over the mapped-host-memory result |
| template | `compareData` of the GPU result against the CPU reference |
| BlackScholes | L1 norm against the CPU implementation <= 1e-6 |
| quasirandomGenerator | Sobol and inverse-CND L1 norms < 1e-6 |
| LargeKernelParameter | both kernels must return the expected integer sum |
| alignedTypes | six aligned/misaligned kernels, zero failures |

Four samples rest on exit status without a self-check, and are recorded as such:

- `clock` prints `Average clocks/block` and never compares it;
- `simplePrintf` prints eight device `printf` lines and returns `EXIT_SUCCESS`;
- `topologyQuery` prints peer/CPU topology;
- `StreamPriorities` prints the priority range and two elapsed times.

Exit 0 still proves something for these four — every `checkCudaErrors` on the
kernel/graph/texture path succeeded and the process ended normally — but it is
not a numeric verdict, and a stronger claim would need the project to invent a
threshold, which it does not do.

## Findings

### 1. A device assert aborts the process instead of reporting an error

Sample: `simpleAssert` (C2, `exit_code = -6` = SIGABRT).

The sample trips a deliberate assert in four threads and requires
`cudaDeviceSynchronize()` to return `cudaErrorAssert`:

```text
simpleAssert.cu:64: void testKernel(int): Device-side assertion `gtid < N' failed.
(×4)
Warning: Queue error: HSA_STATUS_ERROR_EXCEPTION: An HSAIL operation resulted in a hardware exception.
GPU coredump: …
```

The assertion **does** fire and prints correctly. What does not happen is the
recovery: HIP aborts the process (SIGABRT) via an HSA queue exception instead of
returning `hipErrorAssert` from the synchronisation. `hipErrorAssert` exists in
`hip_runtime_api.h` and the runtime even contains the string "device-side assert
triggered", but on `gfx1201` the process never gets the chance to see it. Tried
and measured without change: `HIP_LAUNCH_BLOCKING=1`, `AMD_SERIALIZE_KERNEL=3`,
`HSA_ENABLE_SDMA=0`.

There is no migration route here: the sample's entire subject is "assertions
abort and the host can detect it", and HIP's behaviour is fatal. Recorded as a
capability gap.

### 2. Two L2-persistence calls have no HIP counterpart

Sample: `simpleAttributes` (C1).

```text
simpleAttributes.cu:143: error: use of undeclared identifier 'cudaLimitPersistingL2CacheSize'
simpleAttributes.cu:187: error: use of undeclared identifier 'cudaCtxResetPersistingL2Cache'
```

HIP 7.15 exposes most of the feature — `hipAccessPolicyWindow`,
`hipStreamSetAttribute`, `hipStreamAttributeAccessPolicyWindow` — and `gfx1201`
reports the capability: `hipDeviceProp_t::persistingL2CacheMaxSize = 8388608`
(8 MB, the whole L2) and `hipDeviceAttributePersistingL2CacheMaxSize` returns the
same. What is missing is the limit and the reset:

- `hipLimit_t` has stack size, printf FIFO, malloc heap and scratch limits only;
  the HIP header states that any other value is treated as
  `hipErrorUnsupportedLimit`, so there is nothing to map
  `cudaLimitPersistingL2CacheSize` to;
- there is no `hipCtxResetPersistingL2Cache` and no other API that demotes
  persisting lines.

Because the device reports 8 MB, the sample would **not** take its waive path
(`persistingL2CacheMaxSize == 0` → `EXIT_WAIVED`); it would run the window test.
So a no-op substitution would report a pass for a test that measured nothing —
the same reasoning that rejected a no-op for `hipProfilerStart()`. Blocked at C1.

### 3. Layered-texture layer counts are not queryable through HIP

Sample: `deviceQueryDrv` (C1).

```text
deviceQueryDrv.cpp:137: error: use of undeclared identifier 'CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE1D_LAYERED_LAYERS'
deviceQueryDrv.cpp:145: error: use of undeclared identifier 'CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE2D_LAYERED_LAYERS'
```

HIPIFY already carries the warning ("unsupported in 'HIP'") for exactly these two
attributes and leaves them untouched. HIP has `hipDeviceAttributeMaxTexture1DLayered`
and `hipDeviceAttributeMaxTexture2DLayered`, but they are the width attributes and
on `gfx1201` `hipDeviceGetAttribute` returns **0** for both. The layer counts do
exist, but only in the device properties:

```text
maxTexture1DLayered = 16384 8192      (width, layers)
maxTexture2DLayered = 16384 16384 8192
```

Mapping the two CUDA attributes to the HIP width attribute would print a wrong
number under the right label, so no rule is added. Blocked at C1.

Two further observations from this sample, both recorded because they shaped the
fix rather than blocked it:

- HIPIFY stopped the translation with `use of undeclared identifier
  'getCudaAttribute'` and then `'_ConvertSMVer2CoresDRV'`, because the driver
  helper overlay only declared the surface `vectorAddDrv` needed. Both names are
  now in both branches of `helper_cuda_drvapi.h` with a contract test.
- `deviceQueryDrv` is host-only (`host_only: true` in the manifest) and maps
  cleanly otherwise: the file is a single `.cpp`, and the driver-API calls that
  HIPIFY rewrites all exist in HIP.

### 4. `__grid_constant__` has no HIP equivalent and is safe to remove (fixed by rule)

Sample: `LargeKernelParameter` (was C1; now C3).

```text
LargeKernelParameter.cu:62:31: error: unknown type name '__grid_constant__'
```

`__grid_constant__` is CUDA's kernel-parameter qualifier (CUDA 11.7+): it marks a
by-value parameter as constant for the whole grid so the compiler can pass it by
reference into constant memory instead of copying it per thread. Clang 23 in HIP
mode rejects the token outright, and a three-line reproduction fails the same way
outside the sample.

Every HIP kernel argument is copied once into the kernarg segment for the dispatch
and that memory is read-only in the kernel, so a parameter is already
grid-constant with or without the annotation. `HIP-GRID-CONSTANT-001` removes the
token (and one following space, so `const` stays intact) and the sample passes,
including its 32 KB parameter path:

```text
Kernel 4KB parameter limit - time (us):94.3762
Kernel 32,764 byte parameter limit - time (us):148.353
Test passed!
```

### 5. A sample's own host-side check can be defeated by signed-overflow UB

Sample: `simpleOccupancy` (was C2: `Test failed` on element 65536; now C3 with
`-fwrapv`).

The failure message is absurd on its face:

```text
element 65536 expected 0 actual 0
Test failed
```

The values print equal because the sample computes `i*i` for `i` up to 999,999 in
32-bit `int`, which overflows at `i = 65536`. The comparison
`array[i] != i * i` and the printed `i * i` are then folded differently by the
compiler: the comparison keeps the 64-bit value `0x100000000`, the print truncates
to `0`. Measured with a standalone host program:

| Compiler | `-O0` | `-O2` | `-O3` |
|---|---|---|---|
| clang 23 (the host compiler hipcc uses) | pass | **fails at 65536** | **fails at 65536** |
| g++ 13 (what nvcc uses on this platform) | — | pass | pass |

So this is not a HIP API gap and not a ROCm defect: it is undefined behaviour in
the sample that the clang host compiler exploits and GCC does not. Compiling with
`-fwrapv` defines the wrap-around and reproduces what the CUDA build computes.
The spec declares the flag (`build.extra_flags`) and the reason; the sample's
check still runs and still has to pass.

### 6. A multi-device sample needs a code object per device

Samples: `simpleCallback` and `cudaOpenMP` (both were C2; now C3).

The target enumerates two GPUs (`gfx1201` and the `gfx1036` iGPU) and both samples
launch on every device they find. Built for `gfx1201` alone, the iGPU launches
fail:

```text
hipGetLastError() after the launch = 218  (hipErrorInvalidKernelFile)
```

Both samples read back stale buffers and report `Failure`/exit 1, while their
discrete-GPU workloads pass. Instrumenting a copy of `simpleCallback` in `/tmp`
(never the pinned checkout) shows it exactly: every workload on device 1 prints
the un-incremented host values. Building the same source with
`--offload-arch=gfx1201 --offload-arch=gfx1036` makes all eight workloads pass:

```text
Total of 8 workloads finished:
Success
```

The CUDA build has the same requirement — its `CMakeLists.txt` sets a
`CMAKE_CUDA_ARCHITECTURES` list, i.e. a fat binary — so this is a build-setting
gap in the pipeline, not a sample defect. The specs opt in with
`build.all_device_architectures`, and the pipeline emits one `--offload-arch` per
enumerated architecture. Every other spec still builds for the target
architecture only, which is what P0/P1 evidence was recorded with.

### 7. `simpleMPI` has nothing to run on (skipped)

The sample needs an MPI implementation and a launcher (`mpirun`/`mpiexec`); the
container has neither (`/usr/include/mpi.h` absent, no `mpicc`), although
`libopenmpi-dev` is available from the distribution. Two things are missing, and
both are decisions rather than code:

1. installing MPI changes the recorded target environment (the environment check
   does not currently know about MPI);
2. the run stage executes `<binary> <args>` in the run directory; an MPI sample
   needs a launcher in front of the binary, which the spec format does not model.

No spec was written, so `run-batch` skips the sample with a message instead of
failing it.

## Migration-side changes made by this batch

Every change below is a deterministic, tested transformation or a spec
capability; none of them edits a CUDA sample.

| Change | Why it was needed | Test |
|---|---|---|
| Rule `HIP-GRID-CONSTANT-001` | HIP rejects `__grid_constant__`; kernel arguments are already grid-constant in HIP's kernarg segment, so the qualifier is removed with its following space and `const` is kept | `tests/test_rules.py` |
| Spec `build.extra_flags` | some samples need one extra hipcc flag for a measured reason (`-fopenmp`, `-fwrapv`); each entry must be a single flag token | `tests/test_spec.py`, `tests/test_pipeline_run.py` |
| Spec `build.all_device_architectures` | multi-device samples need a code object per enumerated GPU, like CUDA's `CMAKE_CUDA_ARCHITECTURES` list | `tests/test_spec.py`, `tests/test_pipeline_run.py` |
| `environment.gfx_architectures()` | the pipeline needs the enumerated architecture list, in rocminfo order, not just the primary device | used by `pipeline._build_command`, pinned by `tests/test_pipeline_run.py` |
| Overlay `helper_cuda_drvapi.h`: `getCudaAttribute` | `deviceQueryDrv` reads every device attribute through it; the parse branch declared nothing, so hipify-clang stopped at "use of undeclared identifier" | `tests/test_spec.py` driver-overlay contract |
| Overlay `helper_cuda_drvapi.h`: `_ConvertSMVer2CoresDRV` | same; the sample calls it twice to print cores per SM | `tests/test_spec.py` driver-overlay contract |
| Per-sample specs for 19 P2 samples | each spec is the only place that knows how a sample is built, run and accepted | `tests/test_spec.py` |

Suite: 188 tests; 184 pass, 3 are skipped (driver-overlay contract checks that
do not apply to that header) and 1 errors. The error is
`test_cuda_12_9_official_syntax`, which reads headers from
`/home/mark/cuda-12.9/include`; on this host the CUDA 12.9 root is
`/usr/local/cuda-12.9`. It failed before this batch as well and is unrelated to it.

## Incidental observations

- The overlay's `_ConvertSMVer2Cores`/`_ConvertSMVer2ArchName` tables are CUDA's,
  so `clock` and `template` print `GPU Device 0: "Blackwell" with compute
  capability 12.0` and `MapSMtoCores for SM 10.3 is undefined` for the iGPU. HIP
  reports NVIDIA-style major/minor numbers for AMD devices; the name table is
  cosmetic output from the migrated helper, not a runtime report.
- `_SMversion = deviceProp.major << 4 + deviceProp.minor` in `simpleCallback`
  (`<<` binds tighter than `+`) is unchanged from upstream and prints 12.0/10.3
  for both devices; the sample only uses the value for a capability gate.

## What this batch does not claim

- No support claim for the 153 samples outside P0, P1 and P2.
- `simpleMPI` is skipped, not passed.
- The four exit-status-only samples are recorded as such and carry no numeric
  verdict.
- `-fwrapv` is claimed for `simpleOccupancy` only, where the UB was measured;
  it is not applied to any other sample.
- `build.all_device_architectures` is claimed for the two multi-device samples;
  every other result is a single-architecture build on `gfx1201`.
- The `HIP-GRID-CONSTANT-001` argument (HIP kernarg memory is read-only per
  dispatch) is measured on `gfx1201` only.
