"""Adapt one standalone CUDA source file into a normalized case.

This adapter deliberately requires no sidecar descriptor, CMake project or
compile database. A ``.cu`` file is the only mandatory input. Build and run
options that cannot be inferred are supplied as explicit argv tokens.

The adapter describes the case; it does not convert, build or execute it.
"""

from __future__ import annotations

from pathlib import Path

from .case import (
    CASE_ORIGIN_SOURCE,
    CHECK_EXIT_CODE,
    CHECK_STDOUT_CONTAINS,
    CaseBuild,
    CaseCheck,
    CaseRun,
    CaseSpec,
)

DEFAULT_TIMEOUT_SECONDS = 300


class SourceCaseError(ValueError):
    """A standalone source file cannot be described as a case."""


def _non_empty(values: tuple[str, ...], *, label: str) -> tuple[str, ...]:
    tokens: list[str] = []
    for value in values:
        if not isinstance(value, str) or not value:
            raise SourceCaseError(f"{label} entry {value!r} must be a non-empty string")
        tokens.append(value)
    return tuple(tokens)


def _flag_tokens(values: tuple[str, ...]) -> tuple[str, ...]:
    tokens = _non_empty(values, label="build flag")
    for value in tokens:
        if not value.startswith("-") or any(char.isspace() for char in value):
            raise SourceCaseError(
                f"build flag entry {value!r} must be one flag starting with '-'"
            )
    return tokens


def _include_dirs(values: tuple[str | Path, ...]) -> tuple[str, ...]:
    directories: list[str] = []
    for value in values:
        directory = Path(value).expanduser()
        if not directory.is_dir():
            raise SourceCaseError(f"include directory does not exist: {directory}")
        directories.append(str(directory.resolve()))
    return tuple(directories)


def _case_id(value: str | None, source: Path) -> str:
    identifier = value if value is not None else source.stem
    if (
        not identifier
        or identifier != identifier.strip()
        or identifier in {".", ".."}
        or "/" in identifier
        or "\\" in identifier
    ):
        raise SourceCaseError(
            f"case id {identifier!r} must be one path-free, non-empty component"
        )
    return identifier


def case_spec_from_source(
    source: str | Path,
    *,
    case_id: str | None = None,
    include_dirs: tuple[str | Path, ...] = (),
    defines: tuple[str, ...] = (),
    libraries: tuple[str, ...] = (),
    flags: tuple[str, ...] = (),
    run_args: tuple[str, ...] = (),
    timeout_seconds: int = DEFAULT_TIMEOUT_SECONDS,
    expected_exit_code: int = 0,
    expected_stdout: tuple[str, ...] = (),
    compile_only: bool = False,
) -> CaseSpec:
    """Describe a standalone ``.cu`` file without reading any metadata file."""
    path = Path(source).expanduser()
    if not path.exists():
        raise SourceCaseError(f"source file does not exist: {path}")
    if not path.is_file():
        raise SourceCaseError(f"source input must be a .cu file, not a directory: {path}")
    if path.suffix.lower() != ".cu":
        raise SourceCaseError(f"source input must have a .cu suffix: {path}")
    path = path.resolve()

    if isinstance(timeout_seconds, bool) or not isinstance(timeout_seconds, int):
        raise SourceCaseError("timeout_seconds must be an integer")
    if timeout_seconds <= 0:
        raise SourceCaseError("timeout_seconds must be positive")
    if isinstance(expected_exit_code, bool) or not isinstance(expected_exit_code, int):
        raise SourceCaseError("expected_exit_code must be an integer")
    if expected_exit_code < 0:
        raise SourceCaseError("expected_exit_code must not be negative")

    checked_flags = _flag_tokens(flags)
    checked_defines = _non_empty(defines, label="define")
    checked_libraries = _non_empty(libraries, label="library")
    checked_run_args = _non_empty(run_args, label="run argument")
    checked_stdout = _non_empty(expected_stdout, label="expected stdout")

    if compile_only and (checked_run_args or checked_stdout or expected_exit_code != 0):
        raise SourceCaseError("compile-only cases cannot declare run arguments or checks")

    checks: list[CaseCheck] = []
    if not compile_only:
        checks.append(CaseCheck(CHECK_EXIT_CODE, expected_exit_code))
        checks.extend(CaseCheck(CHECK_STDOUT_CONTAINS, text) for text in checked_stdout)

    return CaseSpec(
        case_id=_case_id(case_id, path),
        origin=CASE_ORIGIN_SOURCE,
        source_root=str(path.parent),
        build=CaseBuild(
            sources=(path.name,),
            include_dirs=_include_dirs(include_dirs),
            defines=checked_defines,
            libraries=checked_libraries,
            flags=checked_flags,
        ),
        run=CaseRun(
            args=checked_run_args,
            timeout_seconds=timeout_seconds,
            enabled=not compile_only,
        ),
        checks=tuple(checks),
        notes="standalone CUDA source; no case descriptor required",
    )
