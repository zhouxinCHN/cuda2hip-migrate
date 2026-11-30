# Evidence

Evidence is recorded per sample and per environment.

Required fields:

- CUDA Samples tag and commit;
- sample path;
- ROCm, HIP, driver and GPU architecture;
- compiler and optimization level;
- include directories and libraries;
- pre-HIPIFY redirects;
- post-HIPIFY rule hits;
- C1/C2/C3 result;
- success marker or golden comparison;
- known limitations;
- artifact path and log hashes.

Do not record a sample as supported without evidence. A blocked or unsupported
sample remains visible in the support matrix.

Acceptance evidence:

- `p0-baseline-rocm10-gfx1201.md` — the six P0 samples, all at C3 on the target
  environment;
- `p1-batch-rocm10-gfx1201.md` — the nine P1 samples: six at C3, three blocked,
  with the ROCm-side findings and their minimal reproductions;
- `p2-batch-rocm10-gfx1201.md` — the twenty P2 samples: nineteen executed
  (sixteen at C3, three blocked) and `simpleMPI` skipped, with the measured
  findings for each blocked sample;
- `p0-baseline-rocm7.2.4-gfx1100.md` — the earlier interim run, archived. Do not
  quote it as a current result.

Planning artifacts:

- `milestone-m1-m4-api-test-matrix.md` — readable sample-by-sample Runtime/Driver
  API matrix for development-plan milestones M1-M4, plus a separate math-library
  API table for cuBLAS, cuFFT, cuRAND, cuSOLVER and cuSPARSE;
- `milestone-m1-m4-api-matrix.csv` — machine-readable sample-level matrix,
  including `math_api_count` and `math_apis`;
- `milestone-m1-m4-api-index.csv` — API-to-sample reverse index for test planning.

Regenerate them with `python3 scripts/generate_milestone_api_matrix.py`. These
files describe API references, not passing support.

Kernel syntax inventory:

- `milestone-m1-m4-kernel-features.md` — 57-item CUDA C++ syntax checklist
  applied to each M1-M4 milestone, with representative samples. 38 items are
  observed; 19 are not observed in M1-M4;
- `milestone-m1-m4-kernel-features.csv` — per-sample Kernel feature tags.

Regenerate them with `python3 scripts/analyze_milestone_kernel_features.py`.
The 57-item checklist is a local inventory scope, not an official CUDA syntax
total. These files are static source inventories, not C1/C2/C3 results.

CUDA 12.9 official baseline inventory:

- `cuda-12.9-official-syntax-inventory.md` — CUDA 12.9 Programming Guide
  section counts, CUDA 12.9 header counts, math-library C API counts,
  Thrust/CUB/CCCL public-header surface, and M1-M4 sample usage, kept as
  separate dimensions;
- `cuda-12.9-guide-sections.csv` — one row per Programming Guide h1-h4 heading;
- `cuda-12.9-api-surface.csv` — per-family C API declaration counts and
  Thrust/CUB/CCCL public-header counts.

Regenerate them with `python3 scripts/analyze_cuda_12_9_official_syntax.py`.
The guide snapshot and header manifest are under `artifacts/`, which is not
tracked. The report does not claim a single official CUDA syntax total.
