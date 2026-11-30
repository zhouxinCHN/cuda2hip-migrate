"""Convert, build, run and verify one standalone CUDA source file.

This is the execution counterpart to :mod:`source_case`: the adapter needs only
a ``.cu`` file, and this module turns that case into HIP source, a hipcc binary
and a run record. It uses the same conversion core as the sample pipeline and
the generic converter; it does not use sample C1/C2/C3 acceptance.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import cast

from . import environment
from .case import (
    CHECK_EXIT_CODE,
    CHECK_STDOUT_CONTAINS,
    OVERALL_BLOCKED,
    OVERALL_FAILED,
    OVERALL_PASSED,
    SEMANTIC_FAILED,
    SEMANTIC_NOT_EVALUATED,
    SEMANTIC_NOT_RUN,
    SEMANTIC_PASSED,
    STAGE_FAILED,
    STAGE_NOT_RUN,
    STAGE_PASSED,
    STRENGTH_BUILD_ONLY,
    STRENGTH_EXIT_STATUS_ONLY,
    STRENGTH_VERIFIED,
    CaseCheckResult,
    CaseResult,
    CaseSpec,
    OverallStatus,
    SemanticStatus,
    StageStatus,
)
from .conversion import (
    HEADER_SUFFIXES,
    ConversionRequest,
    ConversionResult,
    ConversionState,
    TranslationUnit,
    packaged_overlay,
    run_conversion,
)
from .cuda_root import CudaRoot, resolve_cuda_root
from .hipify import HipifyError
from .process import ToolError, require_tool, run_logged
from .workspace import WorkspaceError, temp_environment, temp_root as workspace_temp_root

EVIDENCE_SCHEMA = 1
BUILD_TIMEOUT_SECONDS = 900


class VerifyError(RuntimeError):
    """A standalone verification request cannot be executed."""


@dataclass(frozen=True)
class VerifyRun:
    """The durable result of one standalone source verification."""

    case_id: str
    status: str
    evidence: dict[str, object]
    directory: Path
    evidence_path: Path

    @property
    def exit_code(self) -> int:
        if self.status == OVERALL_PASSED:
            return 0
        if self.status == OVERALL_BLOCKED:
            return 2
        return 1


def _stage(root: Path, name: str) -> Path:
    directory = root / name
    if directory.exists():
        shutil.rmtree(directory)
    directory.mkdir(parents=True)
    return directory


def _clear_stage(root: Path, name: str) -> None:
    directory = root / name
    if directory.exists():
        shutil.rmtree(directory)


def _source_path(case: CaseSpec) -> Path:
    if len(case.build.sources) != 1:
        raise VerifyError("verify requires exactly one source file")
    path = Path(case.source_root).expanduser().resolve() / case.build.sources[0]
    if not path.is_file():
        raise VerifyError(f"source file does not exist: {path}")
    return path


def _copy_source_tree(source: Path, destination: Path) -> None:
    """Copy the source and its sibling headers, leaving unrelated files alone."""
    shutil.copy2(source, destination / source.name)
    source_parent = source.parent
    for sibling in sorted(source_parent.iterdir()):
        if not sibling.is_file() or sibling.name == source.name:
            continue
        if sibling.suffix.lower() in HEADER_SUFFIXES:
            shutil.copy2(sibling, destination / sibling.name)
    if not (destination / source.name).is_file():
        raise VerifyError(f"source file was not staged: {source}")


def _limitations(cuda_root: CudaRoot) -> tuple[str, ...]:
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
    return tuple(limitations)


def _defines(case: CaseSpec, requirements: dict[str, object]) -> tuple[str, ...]:
    values = list(case.build.defines)
    names = {value.split("=", 1)[0] for value in values}
    for value in cast(list[object], requirements.get("compile_definitions", [])):
        text = str(value)
        name = text.split("=", 1)[0]
        if name not in names:
            values.append(text)
            names.add(name)
    return tuple(values)


def _include_dirs(
    case: CaseSpec,
    adapted: Path,
    requirements: dict[str, object],
) -> tuple[Path, ...]:
    candidates = [
        adapted,
        *[Path(str(item)) for item in cast(list[object], requirements.get("include_dirs", []))],
        *[Path(item) for item in case.build.include_dirs],
    ]
    seen: set[Path] = set()
    result: list[Path] = []
    for candidate in candidates:
        resolved = candidate.expanduser().resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        result.append(resolved)
    return tuple(result)


def _build_command(
    case: CaseSpec,
    *,
    adapted: Path,
    requirements: dict[str, object],
    arch: str | None,
    binary: Path,
) -> list[str]:
    sources = [adapted / name for name in case.build.sources]
    missing = [str(source) for source in sources if not source.is_file()]
    if missing:
        raise VerifyError(f"adapted tree is missing source(s): {missing}")

    return [
        "hipcc",
        "-O3",
        "-std=c++17",
        *([f"--offload-arch={arch}"] if arch else []),
        *case.build.flags,
        *[f"-D{value}" for value in _defines(case, requirements)],
        *[
            item
            for directory in _include_dirs(case, adapted, requirements)
            for item in ("-I", str(directory))
        ],
        *[str(source) for source in sources],
        "-o",
        str(binary),
        *[f"-l{library}" for library in case.build.libraries],
    ]


@dataclass(frozen=True)
class _BuildOutcome:
    status: StageStatus
    command: list[str]
    returncode: int | None
    log: Path
    tail: str = ""


def _build(
    case: CaseSpec,
    *,
    adapted: Path,
    requirements: dict[str, object],
    arch: str | None,
    work: Path,
    temp_dir: Path,
) -> _BuildOutcome:
    binary = work / case.case_id
    binary.unlink(missing_ok=True)
    command = _build_command(
        case,
        adapted=adapted,
        requirements=requirements,
        arch=arch,
        binary=binary,
    )
    log = work / "build.log"
    try:
        require_tool("hipcc")
        result = run_logged(
            command,
            cwd=adapted,
            timeout=BUILD_TIMEOUT_SECONDS,
            env=temp_environment(temp_dir / "hipcc"),
        )
    except (ToolError, OSError, subprocess.TimeoutExpired) as error:
        log.write_text(f"$ {' '.join(command)}\n\nERROR: {error}\n", encoding="utf-8")
        return _BuildOutcome(STAGE_FAILED, command, None, log, str(error))

    log.write_text(
        f"$ {' '.join(command)}\n\n{result.stdout}{result.stderr}",
        encoding="utf-8",
    )
    if result.returncode != 0:
        return _BuildOutcome(STAGE_FAILED, command, result.returncode, log, result.tail)
    if not binary.is_file():
        return _BuildOutcome(
            STAGE_FAILED,
            command,
            result.returncode,
            log,
            "hipcc reported success but produced no binary",
        )
    return _BuildOutcome(STAGE_PASSED, command, result.returncode, log)


@dataclass(frozen=True)
class _RunOutcome:
    status: StageStatus
    command: list[str]
    exit_code: int | None
    stdout: str
    log: Path


def _run(
    case: CaseSpec,
    *,
    binary: Path,
    work: Path,
    temp_dir: Path,
) -> _RunOutcome:
    run_dir = _stage(work, "run")
    command = [str(binary), *case.run.args]
    log = work / "run.log"
    try:
        result = run_logged(
            command,
            cwd=run_dir,
            timeout=case.run.timeout_seconds,
            env=temp_environment(temp_dir / "run"),
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        log.write_text(f"$ {' '.join(command)}\n\nERROR: {error}\n", encoding="utf-8")
        return _RunOutcome(STAGE_FAILED, command, None, "", log)

    log.write_text(f"$ {' '.join(command)}\n\n{result.stdout}{result.stderr}", encoding="utf-8")
    return _RunOutcome(STAGE_PASSED, command, result.returncode, result.stdout, log)


def _checks(
    case: CaseSpec,
    *,
    run_status: StageStatus,
    exit_code: int | None,
    stdout: str,
) -> tuple[CaseCheckResult, ...]:
    results: list[CaseCheckResult] = []
    for check in case.checks:
        if run_status != STAGE_PASSED:
            results.append(CaseCheckResult(check.kind, check.expected, None, STAGE_NOT_RUN))
            continue
        if check.kind == CHECK_EXIT_CODE:
            passed = exit_code == check.expected
            results.append(
                CaseCheckResult(
                    check.kind,
                    check.expected,
                    exit_code,
                    STAGE_PASSED if passed else STAGE_FAILED,
                )
            )
            continue
        if check.kind == CHECK_STDOUT_CONTAINS:
            expected = str(check.expected)
            present = expected in stdout
            results.append(
                CaseCheckResult(
                    check.kind,
                    check.expected,
                    expected if present else None,
                    STAGE_PASSED if present else STAGE_FAILED,
                )
            )
            continue
        raise VerifyError(f"unknown check kind: {check.kind}")
    return tuple(results)


def _strength(case: CaseSpec) -> str:
    if not case.run.enabled:
        return STRENGTH_BUILD_ONLY
    if any(check.kind == CHECK_STDOUT_CONTAINS for check in case.checks):
        return STRENGTH_VERIFIED
    return STRENGTH_EXIT_STATUS_ONLY


def _case_result(
    case: CaseSpec,
    *,
    conversion_status: StageStatus,
    build_status: StageStatus,
    run_status: StageStatus,
    exit_code: int | None,
    stdout: str,
    limitations: tuple[str, ...],
) -> CaseResult:
    checks = _checks(case, run_status=run_status, exit_code=exit_code, stdout=stdout)
    uses_stdout = any(check.kind == CHECK_STDOUT_CONTAINS for check in case.checks)

    if run_status == STAGE_NOT_RUN:
        semantic_status: SemanticStatus = SEMANTIC_NOT_RUN
    elif uses_stdout:
        semantic_status = (
            SEMANTIC_PASSED
            if run_status == STAGE_PASSED and all(check.passed for check in checks)
            else SEMANTIC_FAILED
        )
    else:
        semantic_status = SEMANTIC_NOT_EVALUATED

    if conversion_status != STAGE_PASSED or build_status != STAGE_PASSED:
        overall_status: OverallStatus = OVERALL_BLOCKED
    elif run_status == STAGE_NOT_RUN:
        overall_status = OVERALL_PASSED
    elif run_status == STAGE_PASSED and all(check.passed for check in checks):
        overall_status = OVERALL_PASSED
    else:
        overall_status = OVERALL_FAILED

    return CaseResult(
        case_id=case.case_id,
        conversion_status=conversion_status,
        build_status=build_status,
        run_status=run_status,
        checks=checks,
        semantic_status=semantic_status,
        verification_strength=_strength(case),
        overall_status=overall_status,
        limitations=limitations,
    )


def _changes_payload(state: ConversionState | None) -> list[dict[str, object]]:
    if state is None:
        return []
    return [
        {"file": relative, **change.as_dict()}
        for relative, change in state.changes
    ]


def _write_evidence(
    directory: Path,
    evidence: dict[str, object],
    state: ConversionState | None,
) -> Path:
    changes = _changes_payload(state)
    (directory / "changes.jsonl").write_text(
        "".join(json.dumps(item, sort_keys=True) + "\n" for item in changes),
        encoding="utf-8",
    )
    path = directory / "evidence.json"
    path.write_text(json.dumps(evidence, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path


def verify_source_case(
    case: CaseSpec,
    *,
    output_root: Path,
    arch: str | None = None,
    cuda_root: CudaRoot | None = None,
) -> VerifyRun:
    """Run one standalone case through conversion, build, run and checks."""
    source = _source_path(case)
    root = Path(output_root).expanduser().resolve()
    if root.exists() and not root.is_dir():
        raise VerifyError(f"output root is not a directory: {root}")
    root.mkdir(parents=True, exist_ok=True)
    directory = root / case.case_id
    if directory.exists() and not directory.is_dir():
        raise VerifyError(f"case output is not a directory: {directory}")
    directory.mkdir(parents=True, exist_ok=True)
    if directory == source.parent:
        raise VerifyError(
            "output case directory must not be the source directory: "
            f"{directory}"
        )
    try:
        temp = workspace_temp_root(directory, case.case_id)
    except WorkspaceError as error:
        raise VerifyError(str(error)) from error

    selected_arch = arch or environment.primary_gfx_architecture()
    selected_root = cuda_root or resolve_cuda_root(temp / "cuda-root")
    limitations = _limitations(selected_root)

    source_stage = _stage(directory, "source")
    _copy_source_tree(source, source_stage)
    preprocessed = _stage(directory, "preprocessed")
    shutil.copytree(source_stage, preprocessed, dirs_exist_ok=True)
    _clear_stage(directory, "hipified")
    _clear_stage(directory, "adapted")

    state = ConversionState()
    conversion: ConversionResult | None = None
    conversion_status: StageStatus = STAGE_NOT_RUN
    conversion_error = None
    try:
        conversion = run_conversion(
            ConversionRequest(
                input_root=source.parent,
                preprocessed=preprocessed,
                hipified=directory / "hipified",
                adapted=directory / "adapted",
                overlay=packaged_overlay(),
                cuda_root=selected_root,
                units=(TranslationUnit(Path(source.name)),),
                temp_dir=temp / "hipify",
                request_defines=case.build.defines,
                redirects=None,
                recursive=False,
                include_dirs=tuple(Path(item) for item in case.build.include_dirs),
                standalone_headers=True,
                cuda_version_define=True,
                inspect_residuals=True,
                stop_on_hipify_error=True,
            ),
            state=state,
        )
        conversion_status = STAGE_PASSED
    except (HipifyError, ToolError, OSError) as error:
        conversion_status = STAGE_FAILED
        conversion_error = str(error)

    evidence: dict[str, object] = {
        "schema_version": EVIDENCE_SCHEMA,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "case": case.as_dict(),
        "status": OVERALL_BLOCKED,
        "arch": selected_arch,
        "cuda_root": selected_root.as_dict(),
        "environment": environment.evidence_environment(),
        "output": {
            "root": str(root),
            "case": str(directory),
            "source": str(directory / "adapted"),
            "temp": str(temp),
        },
        "conversion": {
            "status": conversion_status,
            "error": conversion_error,
            "requirements": conversion.requirements if conversion else None,
            "redirects": (
                [
                    {"header": item.header, "replacement": item.replacement}
                    for item in conversion.redirects
                ]
                if conversion
                else []
            ),
            "issues": [issue.as_dict() for issue in state.issues],
            "changes_count": len(state.changes),
        },
        "build": {"status": STAGE_NOT_RUN},
        "run": {"status": STAGE_NOT_RUN},
        "limitations": list(limitations),
    }

    def finish(
        build_status: StageStatus,
        run_status: StageStatus,
        exit_code: int | None,
        stdout: str,
    ) -> VerifyRun:
        result = _case_result(
            case,
            conversion_status=conversion_status,
            build_status=build_status,
            run_status=run_status,
            exit_code=exit_code,
            stdout=stdout,
            limitations=limitations,
        )
        evidence["result"] = result.as_dict()
        evidence["status"] = result.overall_status
        evidence_path = _write_evidence(directory, evidence, state)
        return VerifyRun(
            case_id=case.case_id,
            status=result.overall_status,
            evidence=evidence,
            directory=directory,
            evidence_path=evidence_path,
        )

    if conversion_status != STAGE_PASSED:
        return finish(STAGE_NOT_RUN, STAGE_NOT_RUN, None, "")

    requirements = conversion.requirements if conversion else {}
    build = _build(
        case,
        adapted=directory / "adapted",
        requirements=requirements,
        arch=selected_arch,
        work=directory,
        temp_dir=temp,
    )
    evidence["build"] = {
        "status": build.status,
        "command": build.command,
        "returncode": build.returncode,
        "log": str(build.log),
        "tail": build.tail,
    }
    if build.status != STAGE_PASSED:
        return finish(STAGE_FAILED, STAGE_NOT_RUN, None, "")

    if not case.run.enabled:
        evidence["run"] = {"status": STAGE_NOT_RUN, "enabled": False}
        return finish(STAGE_PASSED, STAGE_NOT_RUN, None, "")

    run = _run(
        case,
        binary=directory / case.case_id,
        work=directory,
        temp_dir=temp,
    )
    evidence["run"] = {
        "status": run.status,
        "command": run.command,
        "exit_code": run.exit_code,
        "log": str(run.log),
    }
    return finish(STAGE_PASSED, run.status, run.exit_code, run.stdout)
