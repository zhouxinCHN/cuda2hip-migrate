"""Normalized case models shared by sample and project acceptance.

``CaseSpec`` describes what must be built, run and checked. ``CaseResult``
records what actually happened at each stage. Neither model knows where the
case came from; adapters translate a sample spec, an arbitrary CUDA source or a
project into these structures.

The existing C1/C2/C3 fields remain in sample evidence for compatibility. These
models add a more precise result without redefining those acceptance levels.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

CASE_SCHEMA_VERSION = 1

CASE_ORIGIN_SAMPLE = "sample"
CASE_ORIGIN_SOURCE = "source"
CASE_ORIGIN_PROJECT = "project"

CHECK_EXIT_CODE = "exit-code"
CHECK_STDOUT_CONTAINS = "stdout-contains"

STAGE_PASSED = "passed"
STAGE_FAILED = "failed"
STAGE_BLOCKED = "blocked"
STAGE_NOT_RUN = "not-run"

SEMANTIC_PASSED = "passed"
SEMANTIC_FAILED = "failed"
SEMANTIC_NOT_EVALUATED = "not-evaluated"
SEMANTIC_NOT_RUN = "not-run"

OVERALL_PASSED = "passed"
OVERALL_FAILED = "failed"
OVERALL_BLOCKED = "blocked"
OVERALL_SKIPPED = "skipped"

STRENGTH_SAMPLE_SELF_CHECK = "sample-self-check"
STRENGTH_EXIT_STATUS_ONLY = "exit-status-only"
STRENGTH_BUILD_ONLY = "build-only"
STRENGTH_VERIFIED = "verified"

StageStatus = Literal["passed", "failed", "blocked", "not-run"]
CheckStatus = Literal["passed", "failed", "not-run"]
SemanticStatus = Literal["passed", "failed", "not-evaluated", "not-run"]
OverallStatus = Literal["passed", "failed", "blocked", "skipped"]


@dataclass(frozen=True)
class CaseModuleObject:
    """A device code object a case loads at run time."""

    source: str
    output: str

    def as_dict(self) -> dict[str, str]:
        return {"source": self.source, "output": self.output}


@dataclass(frozen=True)
class CaseBuild:
    """Build inputs declared by a case, independent of the build backend."""

    sources: tuple[str, ...]
    compiler: str = "hipcc"
    include_dirs: tuple[str, ...] = ()
    defines: tuple[str, ...] = ()
    libraries: tuple[str, ...] = ()
    flags: tuple[str, ...] = ()
    module_objects: tuple[CaseModuleObject, ...] = ()
    separable_compilation: bool = False
    all_device_architectures: bool = False

    def as_dict(self) -> dict[str, object]:
        return {
            "sources": list(self.sources),
            "compiler": self.compiler,
            "include_dirs": list(self.include_dirs),
            "defines": list(self.defines),
            "libraries": list(self.libraries),
            "flags": list(self.flags),
            "module_objects": [item.as_dict() for item in self.module_objects],
            "separable_compilation": self.separable_compilation,
            "all_device_architectures": self.all_device_architectures,
        }


@dataclass(frozen=True)
class CaseRun:
    """Run inputs declared by a case.

    ``enabled`` is false for compile-only cases. Such a case declares no run
    checks and stops after a successful build.
    """

    args: tuple[str, ...] = ()
    launcher: tuple[str, ...] = ()
    timeout_seconds: int = 300
    data_dirs: tuple[str, ...] = ()
    enabled: bool = True

    def as_dict(self) -> dict[str, object]:
        return {
            "enabled": self.enabled,
            "args": list(self.args),
            "launcher": list(self.launcher),
            "timeout_seconds": self.timeout_seconds,
            "data_dirs": list(self.data_dirs),
        }


@dataclass(frozen=True)
class CaseCheck:
    """One expected observation after the run stage."""

    kind: str
    expected: str | int

    def as_dict(self) -> dict[str, object]:
        return {"kind": self.kind, "expected": self.expected}


@dataclass(frozen=True)
class CaseSpec:
    """A normalized description of one build/run/check case."""

    case_id: str
    origin: str
    source_root: str
    build: CaseBuild
    run: CaseRun
    checks: tuple[CaseCheck, ...]
    notes: str = ""

    def as_dict(self) -> dict[str, object]:
        return {
            "schema_version": CASE_SCHEMA_VERSION,
            "case_id": self.case_id,
            "origin": self.origin,
            "source_root": self.source_root,
            "build": self.build.as_dict(),
            "run": self.run.as_dict(),
            "checks": [check.as_dict() for check in self.checks],
            "notes": self.notes,
        }


@dataclass(frozen=True)
class CaseCheckResult:
    """The observed value and status of one declared check."""

    kind: str
    expected: str | int
    actual: object | None
    status: CheckStatus

    @property
    def passed(self) -> bool:
        return self.status == STAGE_PASSED

    def as_dict(self) -> dict[str, object]:
        return {
            "kind": self.kind,
            "expected": self.expected,
            "actual": self.actual,
            "status": self.status,
            "passed": self.passed,
        }


@dataclass(frozen=True)
class CaseResult:
    """Stage-level outcome for one case."""

    case_id: str
    conversion_status: StageStatus
    build_status: StageStatus
    run_status: StageStatus
    checks: tuple[CaseCheckResult, ...]
    semantic_status: SemanticStatus
    verification_strength: str
    overall_status: OverallStatus
    limitations: tuple[str, ...] = ()

    def as_dict(self) -> dict[str, object]:
        return {
            "schema_version": CASE_SCHEMA_VERSION,
            "case_id": self.case_id,
            "conversion_status": self.conversion_status,
            "build_status": self.build_status,
            "run_status": self.run_status,
            "checks": [check.as_dict() for check in self.checks],
            "semantic_status": self.semantic_status,
            "verification_strength": self.verification_strength,
            "overall_status": self.overall_status,
            "limitations": list(self.limitations),
        }
