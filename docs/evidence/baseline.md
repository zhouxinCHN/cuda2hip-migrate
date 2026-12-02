# Evidence baseline

Status: measured on the target environment below with the current code.

Command (Docker container `ubuntu2404`, repository copied to `/tmp/work`):

```bash
make run-specs                                    # 22 samples
python3 scripts/summarize_evidence.py artifacts   # renders the tables below
```

Container: `mark/ubuntu:24.04-rocm10`, host kernel `7.0.0-42-generic`, 2026-12-01.
Unit tests in the same container: 182 run, all passing, 4 skipped.

## Environment (from `evidence.json`)

| Item | Value |
|---|---|
| CUDA Samples | `v12.9` @ `cab7c66b4fcf35b09ea8fbc4c3c1a9272e92d997` |
| ROCm | `10.0.0` (target `10.0.0`) |
| hipcc | HIP version: 7.15.26333-0000000 |
| hipify-clang | AMD LLVM version 23.0.0git |
| GPUs | gfx1201, gfx1036 |
| CUDA headers | 12.9 (`CUDA_VERSION 12090`) |
| Generated | 2026-12-01T12:32:10+00:00 .. 2026-12-01T12:33:01+00:00 |

| Sample | Status | C1 | C2 | C3 | C3 mode | Rule hits | Limitations |
|---|---|---|---|---|---|---|---|
| alignedTypes | rule-fixed | PASS | PASS | PASS | marker | - | - |
| BlackScholes | rule-fixed | PASS | PASS | PASS | marker | - | - |
| clock | rule-fixed | PASS | PASS | PASS | exit-status | - | - |
| cudaOpenMP | rule-fixed | PASS | PASS | PASS | exit-status | - | - |
| deviceQuery | rule-fixed | PASS | PASS | PASS | marker | - | - |
| fp16ScalarProduct | rule-fixed | PASS | PASS | PASS | marker | - | - |
| inlinePTX | rule-fixed | PASS | PASS | PASS | marker | HIP-PTX-INTRINSIC-001:1 | - |
| quasirandomGenerator | rule-fixed | PASS | PASS | PASS | exit-status | - | - |
| scalarProd | rule-fixed | PASS | PASS | PASS | marker | - | - |
| simpleAtomicIntrinsics | rule-fixed | PASS | PASS | PASS | marker | - | - |
| simpleMPI | hipify-direct | PASS | PASS | PASS | marker | - | - |
| simpleMultiCopy | rule-fixed | PASS | PASS | PASS | exit-status | - | - |
| simpleOccupancy | rule-fixed | PASS | PASS | PASS | marker | - | - |
| simplePrintf | rule-fixed | PASS | PASS | PASS | exit-status | - | - |
| simpleStreams | rule-fixed | PASS | PASS | PASS | exit-status | - | - |
| simpleTemplates | rule-fixed | PASS | PASS | PASS | marker | - | - |
| simpleTexture | rule-fixed | PASS | PASS | PASS | marker | - | - |
| simpleZeroCopy | rule-fixed | PASS | PASS | PASS | exit-status | - | - |
| StreamPriorities | rule-fixed | PASS | PASS | PASS | exit-status | - | - |
| template | rule-fixed | PASS | PASS | PASS | exit-status | - | - |
| topologyQuery | rule-fixed | PASS | PASS | PASS | exit-status | - | - |
| vectorAdd | rule-fixed | PASS | PASS | PASS | marker | - | - |

`C3 mode = marker`: the sample's own success marker was observed.
`exit-status`: only exit code 0 was observed; this is weaker and is **not** a
semantic verification claim. `Status` is the pipeline's own classification
(`rule-fixed` includes samples fixed only by the include redirect or a spec
capability; `hipify-direct` means no redirect or rule was needed).

## Boundaries

- One run per sample on one GPU (`gfx1201`, `warpSize == 32`); no repeat runs.
- `gfx1036` (iGPU) is enumerated; only `cudaOpenMP` builds for every enumerated
  architecture (`build.all_device_architectures`).
- No claim for the other 166 manifest samples. Candidate adaptations and the
  samples with no route are in
  `skills/cuda-samples-v12.9-rocm10/references/known-issues.md`; they were not
  run.
- `artifacts/` is git-ignored; this file is the only committed evidence.
