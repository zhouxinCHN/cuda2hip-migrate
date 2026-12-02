"""Project-level CUDA to HIP source migration.

This module is deliberately independent from the CUDA Samples manifest. A
project is described by an input tree and, optionally, a
``compile_commands.json`` file. The converter never builds or runs the result:
building is a separate concern and C1/C2/C3 evidence belongs to the sample
acceptance layer.

The output separates the source a user compiles from the audit trail::

    <output>/src/          converted source tree, relative layout preserved
    <output>/reports/      JSON report, change log, HIPIFY log
    <output>/.migration/   source/preprocessed/hipified stages
    <output>/rocm-migration.cmake

No input file is written to. A failed translation is recorded as blocking and
is not presented as a completed conversion.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from dataclasses import dataclass
from pathlib import Path

from . import __version__, environment
from .compile_db import (  # noqa: F401  (re-exported: public API of this module)
    DEFAULT_EXCLUDED_NAMES,
    DEFAULT_EXCLUDED_PATTERNS,
    ProjectError,
    UnitConflict,
    _configure_cmake,
    _discover_files,
    _normalise_units,
    _parse_compile_arguments,
    _units_from_compile_commands,
    _units_from_tree,
)
from .conversion import (
    ConversionIssue as ProjectIssue,
    ConversionRequest,
    ConversionState,
    TranslationUnit,
    is_within as _within,
    packaged_overlay,
    run_conversion,
)
from .cuda_root import CudaRoot, resolve_cuda_root
from .hipify import hipify_source
from .rules import RULE_IDS, rule_hits
from .workspace import WorkspaceError, temp_root as workspace_temp_root

REPORT_SCHEMA = 1
RULES_PROFILE = "rocm10-cuda12.9"


@dataclass(frozen=True)
class MigrationRequest:
    input_root: Path
    output_root: Path
    cuda_root: CudaRoot | None = None
    compile_commands: Path | None = None
    include_dirs: tuple[Path, ...] = ()
    defines: tuple[str, ...] = ()
    excludes: tuple[str, ...] = ()
    source_patterns: tuple[str, ...] = ()
    force: bool = False
    auto_configure: bool = True
    configure_args: tuple[str, ...] = ()
    rules_profile: str = RULES_PROFILE


@dataclass(frozen=True)
class ConversionOutcome:
    status: str
    report: dict[str, object]
    report_path: Path
    output_root: Path

    @property
    def exit_code(self) -> int:
        return 2 if self.status == "blocked" else 0


def _copy_project_tree(
    source: Path,
    destination: Path,
    *,
    excludes: tuple[str, ...],
    state: ConversionState,
) -> None:
    patterns = tuple(excludes) + DEFAULT_EXCLUDED_PATTERNS
    files = _discover_files(source, patterns, exclude_names=DEFAULT_EXCLUDED_NAMES)

    for relative in files:
        src = source / relative
        dst = destination / relative
        dst.parent.mkdir(parents=True, exist_ok=True)
        if src.is_symlink():
            resolved = src.resolve()
            if not _within(resolved, source):
                state.add(
                    ProjectIssue(
                        kind="symlink-escape",
                        path=relative.as_posix(),
                        message="symlink resolves outside the input tree; not copied",
                        severity="error",
                        blocking=True,
                    )
                )
                continue
            if not resolved.is_file():
                state.add(
                    ProjectIssue(
                        kind="unsupported-symlink",
                        path=relative.as_posix(),
                        message="file symlink does not resolve to a regular file",
                        severity="error",
                        blocking=True,
                    )
                )
                continue
        shutil.copy2(src, dst, follow_symlinks=True)
        state.copied_files.append(relative.as_posix())

    # Directory symlinks are skipped by _discover_files. Report each one so a
    # partial tree is never mistaken for a complete copy.
    for current, dirs, _files in os.walk(source, followlinks=False):
        current_path = Path(current)
        for name in dirs:
            candidate = current_path / name
            if not candidate.is_symlink():
                continue
            relative = candidate.relative_to(source).as_posix()
            state.add(
                ProjectIssue(
                    kind="directory-symlink",
                    path=relative,
                    message="directory symlinks are not followed or copied",
                    severity="error",
                    blocking=True,
                )
            )


def _prepare_output(request: MigrationRequest) -> tuple[Path, Path]:
    input_root = request.input_root.expanduser().resolve()
    output_root = request.output_root.expanduser().resolve()

    if not input_root.is_dir():
        raise ProjectError(f"input directory does not exist: {input_root}")
    if output_root in (Path("/"), Path.home().resolve()):
        raise ProjectError(f"refusing to use {output_root} as the output directory")
    if _within(output_root, input_root):
        raise ProjectError("output directory must not be inside the input directory")
    if _within(input_root, output_root):
        raise ProjectError("input directory must not be inside the output directory")

    if output_root.exists():
        if not output_root.is_dir():
            raise ProjectError(f"output path exists and is not a directory: {output_root}")
        if any(output_root.iterdir()):
            if not request.force:
                raise ProjectError(
                    f"output directory is not empty: {output_root}; use --force to replace it"
                )
            shutil.rmtree(output_root)

    output_root.mkdir(parents=True, exist_ok=True)
    return input_root, output_root


def _cmake_quote(value: str) -> str:
    return '"' + value.replace("\\", "/").replace('"', '\\"') + '"'


def _write_cmake(path: Path, requirements: dict[str, object]) -> None:
    include_dirs = [str(item) for item in requirements["include_dirs"]]  # type: ignore[index]
    compile_definitions = [  # type: ignore[index]
        str(item) for item in requirements["compile_definitions"]
    ]

    lines = [
        "# Generated by rocm-cuda-migrate. Do not edit.",
        "# Link rocm_cuda_migration_dependencies into targets built from src/.",
        "add_library(rocm_cuda_migration_dependencies INTERFACE)",
    ]
    if include_dirs:
        lines.append("target_include_directories(rocm_cuda_migration_dependencies INTERFACE")
        lines.extend(f"  {_cmake_quote(directory)}" for directory in include_dirs)
        lines.append(")")
    if compile_definitions:
        lines.append("target_compile_definitions(rocm_cuda_migration_dependencies INTERFACE")
        lines.extend(f"  {_cmake_quote(define)}" for define in compile_definitions)
        lines.append(")")

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _input_hashes(input_root: Path, units: tuple[TranslationUnit, ...]) -> dict[str, str]:
    return {
        unit.path.as_posix(): _file_sha256(input_root / unit.path)
        for unit in units
        if (input_root / unit.path).is_file()
    }


def _write_reports(
    output_root: Path,
    report: dict[str, object],
    state: ConversionState,
) -> Path:
    reports = output_root / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    report_path = reports / "migration.json"
    report_path.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    changes_path = reports / "changes.jsonl"
    with changes_path.open("w", encoding="utf-8") as handle:
        for relative, change in state.changes:
            payload = {"file": relative, **change.as_dict()}
            handle.write(json.dumps(payload, sort_keys=True) + "\n")
    (reports / "hipify.log").write_text("\n".join(state.logs), encoding="utf-8")
    return report_path


def convert_project(request: MigrationRequest) -> ConversionOutcome:
    """Convert one project tree without compiling or running it."""
    if request.rules_profile != RULES_PROFILE:
        raise ProjectError(
            f"unsupported rules profile {request.rules_profile!r}; expected {RULES_PROFILE!r}"
        )

    input_root, output_root = _prepare_output(request)
    state = ConversionState()
    reports = output_root / "reports"
    try:
        reports.mkdir(parents=True, exist_ok=True)
        project_temp = workspace_temp_root(output_root, input_root.name)
    except (OSError, WorkspaceError) as error:
        raise ProjectError(f"cannot create output workspace: {error}") from error

    work_root = output_root / ".migration"
    work_root.mkdir()
    source_stage = work_root / "source"
    preprocessed_stage = work_root / "preprocessed"
    hipified_stage = work_root / "hipified"
    adapted_stage = output_root / "src"

    cuda_root = request.cuda_root or resolve_cuda_root(work_root)
    cmake_project = (input_root / "CMakeLists.txt").is_file()
    compile_commands = (
        request.compile_commands.expanduser().resolve()
        if request.compile_commands is not None
        else None
    )
    compile_commands_source = "explicit" if compile_commands is not None else "tree"
    configure_record: dict[str, object] | None = None

    if compile_commands is None and request.auto_configure and cmake_project:
        compile_commands, configure_record = _configure_cmake(
            input_root,
            cuda_root=cuda_root,
            project_temp=project_temp,
            configure_args=request.configure_args,
            reports=reports,
        )
        compile_commands_source = "configured"
    elif compile_commands is None and not request.auto_configure and cmake_project:
        configure_record = {
            "mode": "disabled",
            "reason": "automatic CMake configuration is disabled",
        }
        state.add(
            ProjectIssue(
                kind="cmake-configuration-disabled",
                message=(
                    "CMakeLists.txt was found but automatic configuration is "
                    "disabled; tree mode may miss per-target options"
                ),
                severity="warning",
                blocking=False,
            )
        )

    if compile_commands is not None:
        units = _units_from_compile_commands(
            compile_commands,
            input_root=input_root,
            excludes=request.excludes,
            source_patterns=request.source_patterns,
        )
    else:
        units = _units_from_tree(
            input_root,
            excludes=request.excludes,
            source_patterns=request.source_patterns,
            include_dirs=request.include_dirs,
            defines=request.defines,
        )

    _copy_project_tree(
        input_root,
        source_stage,
        excludes=request.excludes,
        state=state,
    )
    shutil.copytree(source_stage, preprocessed_stage)

    if not any(unit.translate for unit in units):
        raise ProjectError("compile database contains no CUDA translation unit")

    conversion = run_conversion(
        ConversionRequest(
            input_root=input_root,
            preprocessed=preprocessed_stage,
            hipified=hipified_stage,
            adapted=adapted_stage,
            overlay=packaged_overlay(),
            cuda_root=cuda_root,
            units=units,
            temp_dir=project_temp / "hipify",
            request_defines=request.defines,
            compile_database=compile_commands is not None,
            hipify=hipify_source,
        ),
        state=state,
    )
    redirects = conversion.redirects
    requirements = conversion.requirements
    _write_cmake(output_root / "rocm-migration.cmake", requirements)

    blocking = any(issue.blocking for issue in state.issues)
    post_rule_changes = [
        change for _relative, change in state.changes if change.rule_id in RULE_IDS
    ]
    report: dict[str, object] = {
        "schema_version": REPORT_SCHEMA,
        "status": "blocked" if blocking else "completed",
        "tool": {"name": "rocm-cuda-migrate", "version": __version__},
        "rules_profile": request.rules_profile,
        "rule_ids": list(RULE_IDS),
        "input": {
            "root": str(input_root),
            "files_copied": len(state.copied_files),
            "translation_unit_hashes": _input_hashes(input_root, units),
        },
        "output": {
            "root": str(output_root),
            "source": str(adapted_stage),
            "reports": str(output_root / "reports"),
            "temp": str(project_temp),
        },
        "environment": environment.evidence_environment(),
        "cuda_root": cuda_root.as_dict(),
        "compile_commands": str(compile_commands) if compile_commands else None,
        "compile_commands_source": compile_commands_source,
        "configure": configure_record,
        "units": state.unit_records,
        "unit_count": len(units),
        "translated_units": state.translated_units,
        "failed_units": state.failed_units,
        "headers": state.header_records,
        "translated_headers": state.translated_headers,
        "failed_headers": state.failed_headers,
        "redirects": {
            "enabled": [
                {
                    "header": redirect.header,
                    "replacement": redirect.replacement,
                }
                for redirect in redirects
            ],
            "hits": state.redirect_hits,
        },
        "rule_hits": rule_hits(post_rule_changes),
        "changes_count": len(state.changes),
        "requirements": requirements,
        "issues": [issue.as_dict() for issue in state.issues],
        "blocking_issues": sum(1 for issue in state.issues if issue.blocking),
        "review_issues": sum(1 for issue in state.issues if not issue.blocking),
    }
    report_path = _write_reports(output_root, report, state)
    return ConversionOutcome(
        status=str(report["status"]),
        report=report,
        report_path=report_path,
        output_root=output_root,
    )
