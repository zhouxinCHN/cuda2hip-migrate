"""Build, run and evidence helpers shared by the sample runner and ``verify``.

``pipeline.run_sample`` and ``verify.verify_source_case`` take different inputs
(``SampleSpec`` vs ``CaseSpec``) and differ in run semantics, so their stage
functions stay separate. What they must never disagree on lives here: the hipcc
command layout, the environment limitations recorded in evidence, and how
evidence JSON is written.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path

from . import environment
from .cuda_root import CudaRoot


def hipcc_command(
    *,
    compiler: str,
    architectures: Iterable[str],
    flags: Iterable[str],
    defines: Iterable[str],
    trailing_flags: Iterable[str] = (),
    include_dirs: Iterable[Path | str],
    sources: Iterable[Path | str],
    binary: Path,
    libraries: Iterable[str],
) -> list[str]:
    """Return one hipcc command line.

    ``trailing_flags`` exist because the sample runner has always emitted a spec's
    ``extra_flags`` after the ``-D`` options; keeping that order keeps recorded
    build commands comparable across versions.
    """
    return [
        compiler,
        "-O3",
        "-std=c++17",
        *[f"--offload-arch={value}" for value in architectures],
        *flags,
        *[f"-D{value}" for value in defines],
        *trailing_flags,
        *[item for directory in include_dirs for item in ("-I", str(directory))],
        *[str(source) for source in sources],
        "-o",
        str(binary),
        *[f"-l{library}" for library in libraries],
    ]


def environment_limitations(cuda_root: CudaRoot) -> list[str]:
    """Return the reasons evidence from this run is not the full baseline."""
    limitations: list[str] = []
    if cuda_root.version is not None and cuda_root.version != 12090:
        limitations.append(
            "hipify-clang parsed against CUDA "
            f"{cuda_root.version_string} headers, not the CUDA 12.9 baseline"
        )
    detected = environment.detected_rocm_version()
    if detected and not detected.startswith(environment.EXPECTED_ROCM):
        limitations.append(
            f"executed on ROCm {detected}, not the ROCm "
            f"{environment.EXPECTED_ROCM} target"
        )
    return limitations


def write_evidence_json(path: Path, evidence: dict[str, object]) -> Path:
    """Write evidence with stable key order and a trailing newline."""
    path.write_text(json.dumps(evidence, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path
