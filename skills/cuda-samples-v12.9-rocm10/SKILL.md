---
name: cuda-samples-v12.9-rocm10
description: Use when adapting, running or reviewing CUDA Samples v12.9 on ROCm 10.0.0 with HIPIFY, the pre-HIPIFY include redirect, the Common helper overlay and the HIP-PTX-INTRINSIC-001 rule; covers commands, how to choose a mechanism for a new adaptation problem, how to record a fix, hipify-clang environment traps, failure signatures and support boundaries.
---

# CUDA Samples v12.9 on ROCm 10.0.0

Chinese counterpart: [SKILL.zh-CN.md](SKILL.zh-CN.md). This file is authoritative; change both together.

```text
Target ROCm:          10.0.0
CUDA Toolkit:         12.9
CUDA Samples:         v12.9, commit cab7c66b4fcf35b09ea8fbc4c3c1a9272e92d997
```

No v13.5 samples, no patch files, no model in the execution path, the checkout is
never modified. Read `docs/handoff.md` for repository state and the development
loop. **This skill is where every adaptation fix gets recorded**; a fix that is
not recorded here (and in `references/known-issues.md`) is unfinished.

## Commands

```bash
make test | make lint | make verify | make env     # env/verify: see docs/handoff.md
python3 -m rocm10_samples_compat list-specs
python3 -m rocm10_samples_compat run-sample --sample vectorAdd [--arch gfx1201] [--artifacts DIR]
python3 -m rocm10_samples_compat run-batch --batch P0_baseline
python3 -m rocm10_samples_compat verify --input FILE.cu [--expect-stdout TEXT] [--compile-only]
python3 -m rocm10_samples_compat convert --input DIR --output DIR [--cuda-root DIR]
```

`run-sample`/`run-batch` exit non-zero if any sample fails C3 or has no spec
(`status=skipped`, `blocked_at=spec`). `convert` converts source only (exit 2 on
a blocking issue) and never claims a build. `verify` does one standalone `.cu`
and records `verification_strength` (`verified`, `exit-status-only`,
`build-only`) instead of C1/C2/C3.

## Pipeline

```text
pinned checkout (read-only)
  -> source/        verbatim copy
  -> preprocessed/  pre-HIPIFY include redirect          (redirects.py)
  -> hipified/      hipify-clang
  -> adapted/       post-HIPIFY rules                    (rules/, only HIP-PTX-INTRINSIC-001)
  -> hipcc build    C1
  -> run            C2
  -> marker / exit status   C3
  -> artifacts/<sample>/evidence.json
```

Every stage keeps its own directory; all temporary files stay under the output
directory (`.tmp/<unit>/...`, `TMPDIR/TMP/TEMP` set for children).

## What exists today

| Mechanism | Id / file | Purpose |
|---|---|---|
| Pre-HIPIFY redirect | `PRE-HIPIFY-INCLUDE-REDIRECT` | route `helper_cuda.h`, `helper_cuda_drvapi.h` to the overlay before HIPIFY |
| Overlay | `overlay/rocm10_compat/helper_cuda.h`, `helper_cuda_drvapi.h`, `parse_support.h` | HIP bodies for CUDA-coupled Common helpers |
| Rule | `HIP-PTX-INTRINSIC-001` | `asm("mov.u32 %0, %%laneid;" : "=r"(x))` → `x = __lane_id()` |

### Redirect

HIPIFY maps `helper_cuda.h` to `hip/hip_runtime_api.h` and the helper definitions
the sample calls vanish; no later rule can restore them because the rewritten
include is indistinguishable from a legitimate one. Routing must happen
**before** HIPIFY. Both default redirects are optional (a Driver-API sample
includes no `helper_cuda.h`), but a declared header that is *still* included
after rewriting is a wiring failure and stops the run. Redirects and rule hits
are recorded in evidence.

### Overlay

`helper_cuda.h` is parsed by hipify-clang (still CUDA, `__HIP_PLATFORM_NVIDIA__`
defined) **and** compiled by hipcc (`__HIPCC__`), so it has two branches: real
bodies under `__HIPCC__`, declaration-only stubs otherwise. A unit test pins
names, arity and the generic `check` template; it does not prove the branches
behave identically. A helper missing from the parse branch shows up as hipify
`use of undeclared identifier '<helper>'` — add it to **both** branches.

Surface: `check`, `checkCudaErrors`, `getLastError`, `getLastCudaError`,
`_ConvertSMVer2Cores`, `_ConvertSMVer2ArchName`, `gpuDeviceInit`,
`gpuGetMaxGflopsDeviceId`, `findCudaDevice` (accepts `-device=N` and
`--device=N`), `checkCudaCapabilities`; `helper_cuda_drvapi.h` adds
`getCudaAttribute<T>`, `_ConvertSMVer2CoresDRV`, `gpuDeviceInitDRV`,
`gpuGetMaxGflopsDeviceIdDRV`, `findCudaDeviceDRV`, `findFatbinPath`. The overlay
also mirrors upstream's `#include <helper_string.h>` (a sample that includes only
`helper_cuda.h` still gets `checkCmdLineFlag`). `parse_support.h` is only a
forced include (`-- -include rocm10_compat/parse_support.h`) for hipify's HIP-mode
re-parse, which lacks host libc declarations; it is never compiled into a sample.
Host-only Common headers (`helper_string.h`, `helper_timer.h`, ...) are used from
the checkout via `-I` and must not be duplicated. Anything outside the surface
must fail at C1 with a missing-symbol error; extend only with test + evidence.

### `HIP-PTX-INTRINSIC-001`

A table, not a translator. It rewrites only a statement of the exact form
`asm("<ptx>" : "=r"(<ident>))` whose PTX matches an entry after whitespace
normalisation; `asm volatile`, multiple operands, other constraints and unknown
PTX are left alone so the compiler's own error stays visible. One entry:
`mov.u32 %0, %%laneid;` → `<ident> = __lane_id()`. Faithful only where the
wavefront is 32 lanes (measured `warpSize == 32` on `gfx1201`; not equivalent on
64-lane CDNA). Adding an entry needs matching contracts on every supported
target, a test, and evidence.

## Choosing a mechanism for a new problem

| Finding | Mechanism |
|---|---|
| A Common helper function/header the sample calls is missing | overlay header + (if a new header name) a `Redirect` in `DEFAULT_REDIRECTS` |
| Source text HIPIFY leaves that has an exact HIP spelling (token, include, call shape) | post-HIPIFY rule in `rules/` |
| Systematic wrong/missing HIPIFY mapping | HIPIFY itself (upstream), not this repo |
| Missing HIP/ROCm API or runtime behaviour | ROCm; record in known-issues as "no route" |
| Build/run recipe for one sample (flags, libraries, launcher, data, module image) | sample spec capability in `spec.py` + `data/specs/<name>.json` |

A rule must: be a pure `str -> (str, changes)` function; skip comments, strings
and literals (use `rules/cpp.py` helpers); be idempotent; have positive,
negative, comment/string and idempotence tests; be registered in
`rules/__init__.py` (`RULES`, `RULE_IDS`). If the rewrite needs a library or
header, add the requirement to `conversion._requirements` and `project._write_cmake` together
with the rule, with a test. Reject a stub that makes a self-check pass while the
measured behaviour is gone.

## Recording a fix (do this in the same commit)

1. `references/known-issues.md`: add an entry from its template — signature,
   minimal reproduction, analysis, mechanism, files/tests, verification command,
   precondition (hardware/ROCm facts the fix relies on).
2. This file: update the tables above (mechanism, surface, rule section) and the
   failure-signature table below.
3. `docs/evidence/baseline.md`: add the sample, C3 mode, date, environment.
4. Re-run `make test` and the sample on the target.

## hipify-clang environment facts

Measured on ROCm 10.0.0 / hipify-clang 23 unless noted. Tool requirements:

1. **CUDA root needs `bin/`** besides `include/` and `nvvm/libdevice/`; without it
   hipify prints `cannot find CUDA installation`, exits 1 and writes nothing.
2. **Skipped conditional blocks stay in the output**: `#if CUDART_VERSION < 5000`
   becomes live under HIP (undefined → 0). Define `CUDART_VERSION=12090` for
   hipify and hipcc.
3. **`--skip-excluded-preprocessor-conditional-blocks`** is required for v12.9
   (Windows-only code such as `sprintf_s` otherwise fails the parse).
4. **`--local-headers`** is needed for quoted local headers; the translated
   `*.hip` header is written next to its input and must be moved. It does not
   translate a header reached only through `-I` (`No local headers detected`).
5. **Check the output, not the exit status**: `[HIPIFY] error`, `Error while
   processing`, or a missing/empty output. A missing source file exits 0. A bare
   `error: must pass in an explicit nvptx64 gpu architecture to 'ptxas'` is
   benign.
6. **`--temp-dir` does not contain every temp file**; also set `TMPDIR` into the
   output root.
7. **CMake CUDA compile commands hide include paths** in
   `--options-file ...includes_CUDA.rsp`; expand `--options-file`/`@file` first.

Project conventions (not tool facts): `--cuda-path` is absolute; the sample
directory is not on hipify's `-I`; HIP headers are kept off the translation
include path (with `__HIP_PLATFORM_NVIDIA__` defined, `<hip/hip_runtime.h>`
selects the NVIDIA backend and references CUDA 12.x-only identifiers, exit 1) so
the overlay branches on `__HIPCC__`.

CUDA 12.9 headers: root needs `include/`, `nvvm/libdevice/libdevice.10.bc`,
`bin/`; clang 23 also needs `libcurand-dev-12-9` and `cuda-cccl-12-9`; samples
including `cuda_profiler_api.h` need `cuda-profiler-api-12-9`; math-library
samples need that library's headers (`libcufft-dev-12-9`). A missing package
looks like a translation failure (`'cufft.h' file not found`) but is not.

## Acceptance

- **C1** hipcc build succeeds. **C2** exits 0. **C3** success marker *or* exit
  status, recorded as `c3.mode`. `exit-status` is weaker than `marker` and must
  be reported so. Compilation alone is not support. Do not lower a check.

### Spec fields

Beyond `sources`, `libraries`, `run.args`, `run.timeout_seconds`, `c3`:
`run.data_dirs` (copied into the run dir; must stay inside the sample; missing →
stop), `run.launcher` (e.g. `["mpirun","-np","2"]`), `build.compiler` (e.g.
`mpicxx`), `build.separable_compilation` (`-fgpu-rdc` for **both** hipify and
hipcc), `build.module_objects` (`[{source, output}]`, `hipcc --genco` into the
run dir under the name the sample looks for), `build.extra_flags` (one argv
token each, reason in `notes`: `-fopenmp`, `-fwrapv`), and
`build.all_device_architectures` (one `--offload-arch` per enumerated GPU;
`--arch` overrides).

## Failure signatures

| Signature | Meaning / action |
|---|---|
| hipify exits 1, no output, `cannot find CUDA installation` | CUDA root lacks `bin/` |
| hipify: `'cufft.h' file not found` | CUDA math headers missing; not a translation failure |
| hipify: `use of undeclared identifier '<helper>'` in an overlay header | helper missing in overlay parse branch |
| hipify: `no matching function for call to 'printf'` | forced include `parse_support.h` missing |
| `error: invalid instruction` with `<inline asm>` | PTX; check `HIP-PTX-INTRINSIC-001`'s table first, otherwise no route |
| `sdkFindFilePath: file <*.fatbin> not found!` | declare `build.module_objects` |
| `use of undeclared identifier 'checkCudaErrors'` etc. | redirect did not fire or helper outside overlay surface |
| second GPU launch returns 218 | `build.all_device_architectures: true` |
| failure message with equal `expected`/`actual` | signed-overflow UB in the sample's host checker → `-fwrapv`, verify g++ vs clang -O2 |
| signatures of adaptations not yet implemented | see `references/known-issues.md` |

## Evidence

`artifacts/<sample>/evidence.json` (git-ignored) records: sample path, tag and
commit, ROCm/HIP/hipify versions, gfx target, CUDA header version, include dirs,
defines, redirects declared and matched, rule hits, C1/C2/C3, C3 mode/marker,
artifact paths, limitations, plus a normalized `case`/`result`. Exit-status-only
samples report `verification_strength=exit-status-only`,
`semantic_status=not-evaluated`. Promote results into
`docs/evidence/baseline.md` by hand with date, environment and command.
