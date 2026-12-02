"""Adapters from CUDA Samples specs and evidence to the normalized case models.

The sample pipeline still executes ``SampleSpec`` unchanged. These adapters make
its declared build/run inputs and its observed stage outcomes available in the
shared form that later API and project cases will use.
"""

from __future__ import annotations

from typing import cast

from .case import (
    CASE_ORIGIN_SAMPLE,
    CHECK_EXIT_CODE,
    CHECK_STDOUT_CONTAINS,
    OVERALL_BLOCKED,
    OVERALL_FAILED,
    OVERALL_PASSED,
    SEMANTIC_FAILED,
    SEMANTIC_NOT_EVALUATED,
    SEMANTIC_NOT_RUN,
    SEMANTIC_PASSED,
    STAGE_BLOCKED,
    STAGE_FAILED,
    STAGE_NOT_RUN,
    STAGE_PASSED,
    STRENGTH_EXIT_STATUS_ONLY,
    STRENGTH_SAMPLE_SELF_CHECK,
    CaseBuild,
    CaseCheck,
    CaseCheckResult,
    CaseModuleObject,
    CaseResult,
    CaseRun,
    CaseSpec,
    CheckStatus,
    OverallStatus,
    SemanticStatus,
    StageStatus,
)
from .spec import ADAPTATION_DEFINES, SampleSpec

_BUILD_BLOCKERS = frozenset({"C1", "build"})
_CONVERSION_BLOCKERS = frozenset({"source", "redirect", "hipify", "rules"})


def case_spec_from_sample(spec: SampleSpec) -> CaseSpec:
    """Translate one sample spec into the backend-independent case model."""
    checks: list[CaseCheck] = [CaseCheck(CHECK_EXIT_CODE, 0)]
    if spec.c3_mode == "marker" and spec.c3_marker is not None:
        checks.append(CaseCheck(CHECK_STDOUT_CONTAINS, spec.c3_marker))

    return CaseSpec(
        case_id=spec.name,
        origin=CASE_ORIGIN_SAMPLE,
        source_root=spec.path,
        build=CaseBuild(
            sources=spec.sources,
            compiler=spec.compiler,
            defines=ADAPTATION_DEFINES,
            libraries=spec.libraries,
            flags=spec.extra_flags,
            module_objects=tuple(
                CaseModuleObject(source=item.source, output=item.output)
                for item in spec.module_objects
            ),
            separable_compilation=spec.separable_compilation,
            all_device_architectures=spec.all_device_architectures,
        ),
        run=CaseRun(
            args=spec.run_args,
            launcher=spec.run_launcher,
            timeout_seconds=spec.timeout_seconds,
            data_dirs=spec.data_dirs,
        ),
        checks=tuple(checks),
        notes=spec.notes,
    )


def _mapping(value: object) -> dict[str, object]:
    return cast(dict[str, object], value) if isinstance(value, dict) else {}


def _stage_status(value: object, *, default: StageStatus = STAGE_NOT_RUN) -> StageStatus:
    if isinstance(value, str) and value in {
        STAGE_PASSED,
        STAGE_FAILED,
        STAGE_BLOCKED,
        STAGE_NOT_RUN,
    }:
        return cast(StageStatus, value)
    return default


def case_result_from_sample(spec: SampleSpec, evidence: dict[str, object]) -> CaseResult:
    """Build the normalized result from the sample pipeline's evidence."""
    case = case_spec_from_sample(spec)
    conversion = _mapping(evidence.get("conversion"))
    build = _mapping(evidence.get("build"))
    run = _mapping(evidence.get("run"))
    c3 = _mapping(evidence.get("c3"))
    blocked_at = evidence.get("blocked_at")

    conversion_status = _stage_status(conversion.get("status"))
    build_status: StageStatus
    if bool(build.get("c1")):
        build_status = STAGE_PASSED
    elif blocked_at in _BUILD_BLOCKERS:
        build_status = STAGE_FAILED
    else:
        build_status = STAGE_NOT_RUN

    exit_code = run.get("exit_code")
    has_exit_code = "exit_code" in run
    run_status: StageStatus
    if bool(run.get("c2")):
        run_status = STAGE_PASSED
    elif has_exit_code or blocked_at == "C2":
        run_status = STAGE_FAILED
    else:
        run_status = STAGE_NOT_RUN

    checks: list[CaseCheckResult] = []
    for check in case.checks:
        check_status: CheckStatus
        if check.kind == CHECK_EXIT_CODE:
            if has_exit_code:
                check_status = STAGE_PASSED if exit_code == 0 else STAGE_FAILED
                actual: object | None = exit_code
            elif blocked_at == "C2":
                check_status = STAGE_FAILED
                actual = None
            else:
                check_status = STAGE_NOT_RUN
                actual = None
        elif check.kind == CHECK_STDOUT_CONTAINS:
            if has_exit_code:
                marker_present = bool(c3.get("marker_present"))
                check_status = STAGE_PASSED if marker_present else STAGE_FAILED
                actual = check.expected if marker_present else None
            else:
                check_status = STAGE_NOT_RUN
                actual = None
        else:  # pragma: no cover - adapters only emit the two checked kinds
            raise AssertionError(f"unknown check kind: {check.kind}")
        checks.append(
            CaseCheckResult(
                kind=check.kind,
                expected=check.expected,
                actual=actual,
                status=check_status,
            )
        )

    uses_marker = any(check.kind == CHECK_STDOUT_CONTAINS for check in case.checks)
    semantic_status: SemanticStatus
    if run_status == STAGE_NOT_RUN:
        semantic_status = SEMANTIC_NOT_RUN
    elif uses_marker:
        marker_check = next(
            (result for result in checks if result.kind == CHECK_STDOUT_CONTAINS),
            None,
        )
        semantic_status = (
            SEMANTIC_PASSED
            if run_status == STAGE_PASSED and marker_check is not None and marker_check.passed
            else SEMANTIC_FAILED
        )
    else:
        semantic_status = SEMANTIC_NOT_EVALUATED

    if bool(c3.get("passed")):
        overall_status: OverallStatus = OVERALL_PASSED
    elif blocked_at in _BUILD_BLOCKERS or blocked_at in _CONVERSION_BLOCKERS:
        overall_status = OVERALL_BLOCKED
    else:
        overall_status = OVERALL_FAILED

    limitations_value = evidence.get("limitations", [])
    limitations = (
        tuple(str(item) for item in limitations_value)
        if isinstance(limitations_value, list)
        else ()
    )

    return CaseResult(
        case_id=case.case_id,
        conversion_status=conversion_status,
        build_status=build_status,
        run_status=run_status,
        checks=tuple(checks),
        semantic_status=semantic_status,
        verification_strength=(
            STRENGTH_SAMPLE_SELF_CHECK if uses_marker else STRENGTH_EXIT_STATUS_ONLY
        ),
        overall_status=overall_status,
        limitations=limitations,
    )


def attach_case_evidence(spec: SampleSpec, evidence: dict[str, object]) -> CaseResult:
    """Add the normalized case and result to sample evidence in place."""
    case = case_spec_from_sample(spec)
    result = case_result_from_sample(spec, evidence)
    evidence["case"] = case.as_dict()
    evidence["result"] = result.as_dict()
    return result
