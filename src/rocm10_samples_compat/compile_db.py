"""Compile-database handling for the project converter.

Reads or generates ``compile_commands.json`` (including CMake configure),
expands response files, filters NVIDIA-only options and turns entries into
translation units. Pure input discovery: it never converts or writes reports.
"""

from __future__ import annotations

import fnmatch
import json
import os
import shlex
import shutil
import subprocess
from pathlib import Path

from .conversion import (
    CUDA_SOURCE_SUFFIXES,
    TRANSLATABLE_SUFFIXES,
    IncludeArgument,
    TranslationUnit,
    is_within as _within,
)
from .cuda_root import CudaRoot
from .process import run_logged
from .workspace import WorkspaceError, temp_environment

class ProjectError(RuntimeError):
    """An input or configuration error prevented migration from starting."""


class UnitConflict(ProjectError):
    """One source file is compiled in more than one incompatible way."""


DEFAULT_EXCLUDED_NAMES = frozenset({".git", ".hg", ".svn", "__pycache__"})


DEFAULT_EXCLUDED_PATTERNS = (
    "*.pyc",
    "*.o",
    "*.obj",
    "*.a",
    "*.so",
    "*.dylib",
    "*.dll",
    "*.exe",
)


#: NVIDIA compiler options that consume the next argument. They are recorded as
#: ignored rather than forwarded blindly to hipify-clang.
_FLAGS_WITH_VALUE = frozenset(
    {
        "-o",
        "-MF",
        "-MT",
        "-MQ",
        "-Xcompiler",
        "-Xptxas",
        "-Xlinker",
        "-Xcudafe",
        "-Xnvlink",
        "-ccbin",
        "--compiler-bindir",
        "-arch",
        "--gpu-architecture",
        "-gencode",
        "--generate-code",
        "--default-stream",
        "--threads",
        "-maxrregcount",
        "--maxrregcount",
        "-isysroot",
        "--sysroot",
        "-target",
        "--target",
    }
)


_INCLUDE_FLAGS = frozenset({"-I", "-isystem", "-iquote", "-idirafter"})


_INCLUDE_PREFIXES = ("-I", "-isystem", "-iquote", "-idirafter")


#: CMake/NVCC may put include and define flags in an options file.  The limits
#: keep a malformed database from turning conversion into an unbounded file
#: walk, while leaving normal compiler response files far below the threshold.
_RESPONSE_FILE_MAX_BYTES = 1_000_000


_RESPONSE_FILE_MAX_DEPTH = 8


_RESPONSE_FILE_MAX_ARGUMENTS = 100_000


def _discover_files(
    root: Path, patterns: tuple[str, ...], *, exclude_names: frozenset[str]
) -> list[Path]:
    """Return regular files under ``root`` in stable relative-path order."""
    found: list[Path] = []
    for current, dirs, files in os.walk(root, followlinks=False):
        current_path = Path(current)
        relative_dir = current_path.relative_to(root)
        kept_dirs: list[str] = []
        for name in sorted(dirs):
            candidate = current_path / name
            relative = relative_dir / name
            if name in exclude_names or _matches_any(relative, patterns, is_dir=True):
                continue
            if candidate.is_symlink():
                # Following directory symlinks invites cycles and escapes the
                # input tree. The copy stage records this as a finding.
                continue
            kept_dirs.append(name)
        dirs[:] = kept_dirs
        for name in sorted(files):
            candidate = current_path / name
            relative = relative_dir / name
            if _matches_any(relative, patterns, is_dir=False):
                continue
            if candidate.is_symlink() and not candidate.is_file():
                continue
            if candidate.is_file():
                found.append(relative)
    return found


def _matches_any(relative: Path, patterns: tuple[str, ...], *, is_dir: bool) -> bool:
    text = relative.as_posix()
    for pattern in patterns:
        if not pattern:
            continue
        normalized = pattern.rstrip("/")
        if "/" not in normalized:
            if relative.name == normalized or fnmatch.fnmatchcase(relative.name, normalized):
                return True
        if fnmatch.fnmatchcase(text, normalized):
            return True
        if is_dir and fnmatch.fnmatchcase(text + "/", pattern):
            return True
    return False


def _resolve_compile_path(value: str, directory: Path) -> Path:
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = directory / path
    return path.resolve()


def _arg_value(arguments: list[str], index: int, flag: str) -> tuple[str, int]:
    if index + 1 >= len(arguments):
        raise ProjectError(f"compile argument {flag!r} has no value")
    return arguments[index + 1], index + 2


def _response_file_path(value: str, *, directory: Path) -> Path:
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = directory / path
    return path.resolve()


def _read_response_file(path: Path, *, depth: int) -> list[str]:
    if depth > _RESPONSE_FILE_MAX_DEPTH:
        raise ProjectError(
            f"response file nesting exceeds {_RESPONSE_FILE_MAX_DEPTH}: {path}"
        )
    if not path.is_file():
        raise ProjectError(f"response file does not exist: {path}")
    try:
        size = path.stat().st_size
    except OSError as error:
        raise ProjectError(f"cannot inspect response file {path}: {error}") from error
    if size > _RESPONSE_FILE_MAX_BYTES:
        raise ProjectError(
            f"response file is larger than {_RESPONSE_FILE_MAX_BYTES} bytes: {path}"
        )
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as error:
        raise ProjectError(f"cannot read response file {path}: {error}") from error
    try:
        return shlex.split(text)
    except ValueError as error:
        raise ProjectError(f"cannot parse response file {path}: {error}") from error


def _expand_response_files(
    arguments: list[str],
    *,
    directory: Path,
    depth: int = 0,
    active: frozenset[Path] = frozenset(),
) -> list[str]:
    """Expand NVCC/Clang ``@file`` and ``--options-file`` arguments.

    CMake commonly emits CUDA include directories in a response file rather
    than on the visible command line.  Without expansion the compile database
    would appear valid but lose every include path hidden in that file.
    """
    expanded: list[str] = []
    index = 0
    while index < len(arguments):
        argument = arguments[index]
        response_value: str | None = None
        consumed = 1
        if argument == "--options-file":
            if index + 1 >= len(arguments):
                raise ProjectError("compile argument '--options-file' has no value")
            response_value = arguments[index + 1]
            consumed = 2
        elif argument.startswith("--options-file="):
            response_value = argument.split("=", 1)[1]
        elif argument.startswith("@") and len(argument) > 1:
            response_value = argument[1:]

        if response_value is None:
            expanded.append(argument)
            index += consumed
            continue

        path = _response_file_path(response_value, directory=directory)
        if path in active:
            raise ProjectError(f"response file cycle detected: {path}")
        tokens = _read_response_file(path, depth=depth)
        expanded.extend(
            _expand_response_files(
                tokens,
                directory=directory,
                depth=depth + 1,
                active=active | {path},
            )
        )
        if len(expanded) > _RESPONSE_FILE_MAX_ARGUMENTS:
            raise ProjectError(
                "expanded compile arguments exceed "
                f"{_RESPONSE_FILE_MAX_ARGUMENTS} entries"
            )
        index += consumed
    return expanded


def _parse_compile_arguments(
    arguments: list[str],
    *,
    directory: Path,
    source_path: Path,
) -> tuple[
    tuple[IncludeArgument, ...],
    tuple[str, ...],
    tuple[str, ...],
    str | None,
    tuple[Path, ...],
    tuple[str, ...],
]:
    """Extract parse-relevant options from an NVCC command line.

    Optimisation, warning, code-generation and linker options do not affect the
    source-to-source parse. They are recorded in ``ignored`` instead of being
    forwarded, because hipify-clang rejects or misinterprets several NVCC-only
    options.
    """
    includes: list[IncludeArgument] = []
    defines: list[str] = []
    undefines: list[str] = []
    forced: list[Path] = []
    ignored: list[str] = []
    standard: str | None = None

    index = 0
    while index < len(arguments):
        arg = arguments[index]
        if not arg:
            index += 1
            continue

        matched_include = next(
            (flag for flag in _INCLUDE_PREFIXES if arg == flag or arg.startswith(flag + "=")),
            None,
        )
        if matched_include is not None:
            flag = matched_include
            if arg == flag:
                value, index = _arg_value(arguments, index, flag)
            elif arg.startswith(flag + "="):
                value = arg[len(flag) + 1 :]
                index += 1
            else:
                value = arg[len(flag) :]
                index += 1
            includes.append(
                IncludeArgument(flag=flag, path=_resolve_compile_path(value, directory))
            )
            continue

        # -I/path (no '='), the form emitted by CMake.
        include_prefix = next(
            (flag for flag in ("-I", "-isystem", "-iquote", "-idirafter") if arg.startswith(flag)),
            None,
        )
        if include_prefix is not None and len(arg) > len(include_prefix):
            value = arg[len(include_prefix) :]
            includes.append(
                IncludeArgument(
                    flag=include_prefix,
                    path=_resolve_compile_path(value, directory),
                )
            )
            index += 1
            continue

        if arg == "-D":
            value, index = _arg_value(arguments, index, arg)
            defines.append(value)
            continue
        if arg.startswith("-D") and len(arg) > 2:
            defines.append(arg[2:])
            index += 1
            continue
        if arg == "-U":
            value, index = _arg_value(arguments, index, arg)
            undefines.append(value)
            continue
        if arg.startswith("-U") and len(arg) > 2:
            undefines.append(arg[2:])
            index += 1
            continue

        if arg == "-std":
            standard, index = _arg_value(arguments, index, arg)
            continue
        if arg.startswith("-std="):
            standard = arg.split("=", 1)[1]
            index += 1
            continue

        if arg == "-include":
            value, index = _arg_value(arguments, index, arg)
            forced.append(_resolve_compile_path(value, directory))
            continue

        if arg in _FLAGS_WITH_VALUE:
            _value, index = _arg_value(arguments, index, arg)
            ignored.append(arg)
            continue

        if arg == source_path.name or arg == str(source_path):
            index += 1
            continue

        # Compiler, -c and -o are structural rather than semantic. Everything
        # else is recorded for review; forwarding unknown options is unsafe.
        if arg not in {"-c"}:
            ignored.append(arg)
        index += 1

    return (
        tuple(includes),
        tuple(defines),
        tuple(undefines),
        standard,
        tuple(forced),
        tuple(ignored),
    )


def _entry_arguments(entry: dict[str, object]) -> list[str]:
    arguments = entry.get("arguments")
    if isinstance(arguments, list) and all(isinstance(item, str) for item in arguments):
        return list(arguments)
    command = entry.get("command")
    if isinstance(command, str) and command.strip():
        return shlex.split(command)
    raise ProjectError(f"compile database entry has neither arguments nor command: {entry!r}")


def _normalise_units(
    candidates: list[TranslationUnit],
    *,
    input_root: Path,
) -> tuple[TranslationUnit, ...]:
    """Merge identical entries and reject one file with incompatible flags."""
    by_path: dict[Path, TranslationUnit] = {}
    targets: dict[Path, set[str]] = {}
    for unit in candidates:
        if unit.path in by_path:
            existing = by_path[unit.path]
            if existing.signature() != unit.signature():
                raise UnitConflict(
                    f"{unit.path.as_posix()} is compiled with incompatible options; "
                    "one converted file cannot represent both configurations"
                )
            targets[unit.path].update(unit.targets)
        else:
            by_path[unit.path] = unit
            targets[unit.path] = set(unit.targets)

    merged: list[TranslationUnit] = []
    for relative in sorted(by_path, key=lambda item: item.as_posix()):
        unit = by_path[relative]
        merged.append(
            TranslationUnit(
                path=relative,
                includes=unit.includes,
                defines=unit.defines,
                undefines=unit.undefines,
                standard=unit.standard,
                forced_includes=unit.forced_includes,
                ignored_arguments=unit.ignored_arguments,
                targets=tuple(sorted(targets[relative])),
                compiler=unit.compiler,
                translate=unit.translate,
            )
        )
    return tuple(merged)


def _cuda_compiler(cuda_root: CudaRoot) -> str | None:
    candidate = cuda_root.path / "bin" / "nvcc"
    if candidate.is_file():
        return str(candidate.resolve())
    return shutil.which("nvcc")


def _cuda_toolkit_root(cuda_root: CudaRoot, compiler: str | None) -> Path | None:
    """Return a CMake-usable toolkit root.

    A synthetic root created for hipify-clang contains only headers, libdevice
    and ``bin/``; it deliberately does not contain CMake's CUDA libraries.  For
    a synthetic root, derive the real toolkit root from the resolved compiler
    instead of handing CMake the incomplete shim.
    """
    if not cuda_root.synthetic:
        return cuda_root.path
    if compiler is None:
        return None
    candidate = Path(compiler).resolve().parent.parent
    if (candidate / "include" / "cuda_runtime.h").is_file():
        return candidate
    return None


def _configure_cmake(
    input_root: Path,
    *,
    cuda_root: CudaRoot,
    project_temp: Path,
    configure_args: tuple[str, ...],
    reports: Path,
) -> tuple[Path, dict[str, object]]:
    """Configure a CMake project inside the output tree and return its database.

    This invokes only ``cmake`` configure, never ``cmake --build``.  The
    configure step is how a project's own targets expose their per-translation-
    unit include paths and defines to the converter.
    """
    build_dir = project_temp / "cmake-build"
    tmp_dir = project_temp / "tmpdir"
    try:
        build_dir.mkdir(parents=True, exist_ok=True)
        temp_environment(tmp_dir)
    except (OSError, WorkspaceError) as error:
        raise ProjectError(f"cannot create CMake temporary directory: {error}") from error

    command = [
        "cmake",
        "-S",
        str(input_root),
        "-B",
        str(build_dir),
        "-DCMAKE_EXPORT_COMPILE_COMMANDS=ON",
    ]
    compiler = _cuda_compiler(cuda_root)
    if compiler is not None:
        command.append(f"-DCMAKE_CUDA_COMPILER={compiler}")
    toolkit_root = _cuda_toolkit_root(cuda_root, compiler)
    if toolkit_root is not None:
        command.append(f"-DCUDAToolkit_ROOT={toolkit_root}")
    command.extend(configure_args)

    try:
        result = run_logged(
            command,
            env=temp_environment(tmp_dir),
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        raise ProjectError(f"cannot run CMake configure: {error}") from error

    reports.mkdir(parents=True, exist_ok=True)
    log_path = reports / "configure.log"
    log_path.write_text(
        "$ " + " ".join(command) + "\n\n" + result.stdout + result.stderr,
        encoding="utf-8",
    )
    if result.returncode != 0:
        raise ProjectError(
            f"CMake configure failed with exit {result.returncode}; see {log_path}\n"
            f"{result.tail}"
        )

    database = build_dir / "compile_commands.json"
    if not database.is_file():
        raise ProjectError(
            "CMake configure completed but did not produce "
            f"{database}; the generator may not support "
            "CMAKE_EXPORT_COMPILE_COMMANDS"
        )
    return database, {
        "mode": "configured",
        "command": command,
        "returncode": result.returncode,
        "build_dir": str(build_dir),
        "log": str(log_path),
        "compile_commands": str(database),
    }


def _units_from_compile_commands(
    database: Path,
    *,
    input_root: Path,
    excludes: tuple[str, ...],
    source_patterns: tuple[str, ...],
) -> tuple[TranslationUnit, ...]:
    if not database.is_file():
        raise ProjectError(f"compile database does not exist: {database}")
    try:
        data = json.loads(database.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ProjectError(f"cannot read compile database {database}: {error}") from error
    if not isinstance(data, list):
        raise ProjectError("compile database must be a JSON array")

    patterns = tuple(excludes) + DEFAULT_EXCLUDED_PATTERNS
    candidates: list[TranslationUnit] = []
    for raw in data:
        if not isinstance(raw, dict):
            raise ProjectError("compile database contains a non-object entry")
        raw_file = raw.get("file")
        raw_directory = raw.get("directory")
        if not isinstance(raw_file, str) or not isinstance(raw_directory, str):
            raise ProjectError("compile database entry needs string 'file' and 'directory'")
        directory = Path(raw_directory).expanduser().resolve()
        source_path = _resolve_compile_path(raw_file, directory)
        if not _within(source_path, input_root):
            continue
        relative = source_path.relative_to(input_root)
        if _matches_any(relative, patterns, is_dir=False):
            continue
        if source_patterns and not any(
            fnmatch.fnmatchcase(relative.as_posix(), pattern) for pattern in source_patterns
        ):
            continue
        if source_path.suffix.lower() not in TRANSLATABLE_SUFFIXES:
            continue

        arguments = _expand_response_files(
            _entry_arguments(raw),
            directory=directory,
        )
        compiler = Path(arguments[0]).name if arguments else None
        compiler_key = (compiler or "").lower()
        translate = (
            source_path.suffix.lower() in CUDA_SOURCE_SUFFIXES or "nvcc" in compiler_key
        )
        includes, defines, undefines, standard, forced, ignored = _parse_compile_arguments(
            arguments[1:] if arguments else [],
            directory=directory,
            source_path=source_path,
        )
        output = raw.get("output")
        targets = (str(output),) if isinstance(output, str) and output else ()
        candidates.append(
            TranslationUnit(
                path=relative,
                includes=includes,
                defines=defines,
                undefines=undefines,
                standard=standard,
                forced_includes=forced,
                ignored_arguments=ignored,
                targets=targets,
                compiler=compiler,
                translate=translate,
            )
        )

    units = _normalise_units(candidates, input_root=input_root)
    if not units:
        raise ProjectError(
            "compile database contains no source file inside the input tree"
        )
    return units


def _units_from_tree(
    input_root: Path,
    *,
    excludes: tuple[str, ...],
    source_patterns: tuple[str, ...],
    include_dirs: tuple[Path, ...],
    defines: tuple[str, ...],
) -> tuple[TranslationUnit, ...]:
    patterns = tuple(excludes) + DEFAULT_EXCLUDED_PATTERNS
    files = _discover_files(input_root, patterns, exclude_names=DEFAULT_EXCLUDED_NAMES)
    includes = tuple(
        IncludeArgument(flag="-I", path=path.expanduser().resolve())
        for path in include_dirs
    )
    units: list[TranslationUnit] = []
    for relative in files:
        if relative.suffix.lower() not in TRANSLATABLE_SUFFIXES:
            continue
        if source_patterns and not any(
            fnmatch.fnmatchcase(relative.as_posix(), pattern) for pattern in source_patterns
        ):
            continue
        units.append(
            TranslationUnit(
                path=relative,
                includes=includes,
                defines=defines,
            )
        )
    if not units:
        raise ProjectError("no translatable source files found in the input tree")
    return tuple(units)
