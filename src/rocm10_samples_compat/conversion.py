"""Shared CUDA to HIP source-conversion core.

The core owns the version-stable conversion stages: pre-HIPIFY include routing,
per-unit and standalone-header HIPIFY, deterministic post-HIPIFY rules,
residual-CUDA inspection and requirement collection.

It deliberately does not discover projects, read compile databases, configure
CMake, write reports, build or run anything. Callers decide which files are
translation units and where the output stages live; this module only converts
the tree it is given.
"""

from __future__ import annotations

import re
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from .cuda_root import CudaRoot
from .hipify import HipifyError, HipifyResult, hipify_source
from .redirects import (
    DEFAULT_REDIRECTS,
    Redirect,
    apply_redirects,
    matched_header,
    remaining_redirect_headers,
)
from .rules import (
    RULE_REQUIREMENTS,
    RuleChange,
    apply_post_hipify_rules,
)
from .rules.cpp import find_directives

TEXT_SUFFIXES = frozenset(
    {".cu", ".c", ".cpp", ".cxx", ".cc", ".cuh", ".h", ".hpp", ".hh", ".inl", ".ipp"}
)
TRANSLATABLE_SUFFIXES = frozenset({".cu", ".c", ".cpp", ".cxx", ".cc"})
HEADER_SUFFIXES = TEXT_SUFFIXES - TRANSLATABLE_SUFFIXES
CUDA_SOURCE_SUFFIXES = frozenset({".cu", ".cuh"})

#: Identifiers that make a header worth a standalone HIPIFY pass even when its
#: includes do not name a CUDA header directly. This is intentionally narrow:
#: translating every project header would change unrelated host code.
CUDA_HEADER_IDENTIFIERS = frozenset(
    {
        "__global__",
        "__device__",
        "__host__",
        "__constant__",
        "__managed__",
        "__shared__",
        "__syncthreads",
        "__ldg",
        "__shfl",
        "__ballot",
        "__activemask",
        "atomicAdd",
        "threadIdx",
        "blockIdx",
        "blockDim",
        "gridDim",
        "warpSize",
    }
)

#: Prefixes used by residual-CUDA inspection. These produce review findings,
#: not automatic rewrites.
CUDA_API_PREFIXES = (
    "cuda",
    "cublas",
    "cufft",
    "curand",
    "cusolver",
    "cusparse",
    "cudnn",
    "nvrtc",
    "nvml",
)

_INCLUDE_RE = re.compile(
    r"^\s*#\s*include\s*(?:<(?P<angle>[^>]+)>|\"(?P<quoted>[^\"]+)\")"
)
_IDENTIFIER_START_RE = re.compile(r"[A-Za-z_]")


@dataclass(frozen=True)
class IncludeArgument:
    """One include-search flag and the path it names."""

    flag: str
    path: Path

    def as_dict(self) -> dict[str, str]:
        return {"flag": self.flag, "path": str(self.path)}


@dataclass(frozen=True)
class TranslationUnit:
    """The parse-relevant view of one translation unit."""

    path: Path  # relative to the input root
    includes: tuple[IncludeArgument, ...] = ()
    defines: tuple[str, ...] = ()
    undefines: tuple[str, ...] = ()
    standard: str | None = None
    forced_includes: tuple[Path, ...] = ()
    ignored_arguments: tuple[str, ...] = ()
    targets: tuple[str, ...] = ()
    compiler: str | None = None
    translate: bool = True

    def signature(self) -> tuple[object, ...]:
        return (
            self.includes,
            self.defines,
            self.undefines,
            self.standard,
            self.forced_includes,
        )

    def as_dict(self) -> dict[str, object]:
        return {
            "path": self.path.as_posix(),
            "includes": [item.as_dict() for item in self.includes],
            "defines": list(self.defines),
            "undefines": list(self.undefines),
            "standard": self.standard,
            "forced_includes": [str(item) for item in self.forced_includes],
            "ignored_arguments": list(self.ignored_arguments),
            "targets": list(self.targets),
            "compiler": self.compiler,
            "translate": self.translate,
        }


@dataclass(frozen=True)
class ConversionIssue:
    """A finding produced by a conversion stage."""

    kind: str
    message: str
    path: str | None = None
    line: int | None = None
    symbol: str | None = None
    occurrences: int = 1
    severity: str = "warning"
    blocking: bool = False

    def as_dict(self) -> dict[str, object]:
        return {
            "kind": self.kind,
            "message": self.message,
            "path": self.path,
            "line": self.line,
            "symbol": self.symbol,
            "occurrences": self.occurrences,
            "severity": self.severity,
            "blocking": self.blocking,
        }


@dataclass
class ConversionState:
    """Mutable counters and audit records for one conversion run."""

    issues: list[ConversionIssue] = field(default_factory=list)
    changes: list[tuple[str, RuleChange]] = field(default_factory=list)
    unit_records: list[dict[str, object]] = field(default_factory=list)
    header_records: list[dict[str, object]] = field(default_factory=list)
    redirects: tuple[Redirect, ...] = ()
    redirect_hits: list[dict[str, str]] = field(default_factory=list)
    features: set[str] = field(default_factory=set)
    logs: list[str] = field(default_factory=list)
    copied_files: list[str] = field(default_factory=list)
    translated_units: int = 0
    failed_units: int = 0
    translated_headers: int = 0
    failed_headers: int = 0
    adapter_defines: set[str] = field(default_factory=set)

    def add(self, issue: ConversionIssue) -> None:
        self.issues.append(issue)


HipifyCallable = Callable[..., HipifyResult]


@dataclass(frozen=True)
class ConversionRequest:
    """The already-discovered tree and units for one conversion run.

    ``preprocessed``, ``hipified`` and ``adapted`` are tool-owned stage
    directories. The caller must not use the input tree as any of them.
    ``compile_database`` enables the warning for CUDA sources that the caller
    copied but did not select for translation.

    Defaults describe a recursively discovered project with per-unit compiler
    options and automatic include-redirect selection. A flat sample tree sets
    ``recursive=False``, supplies its declared ``redirects``, global
    ``include_dirs``/``extra_defines`` and ``clang_args``, and turns off the
    standalone header pass and CUDA-version define.
    """

    input_root: Path
    preprocessed: Path
    hipified: Path
    adapted: Path
    overlay: Path
    cuda_root: CudaRoot
    units: tuple[TranslationUnit, ...]
    temp_dir: Path
    request_defines: tuple[str, ...] = ()
    compile_database: bool = False
    hipify: HipifyCallable = hipify_source
    redirects: tuple[Redirect, ...] | None = None
    require_remaining_redirects: bool = False
    recursive: bool = True
    extra_defines: tuple[str, ...] = ()
    include_dirs: tuple[Path, ...] = ()
    clang_args: tuple[str, ...] = ()
    standalone_headers: bool = True
    cuda_version_define: bool = True
    inspect_residuals: bool = True
    stop_on_hipify_error: bool = False


@dataclass(frozen=True)
class ConversionResult:
    """The audit state and declared requirements of a conversion run."""

    state: ConversionState
    redirects: tuple[Redirect, ...]
    requirements: dict[str, object]


class RedirectValidationError(RuntimeError):
    """A declared include redirect did not fire and the tree still includes it."""

    def __init__(self, headers: tuple[str, ...]):
        self.headers = headers
        super().__init__(
            "declared redirect(s) did not fire; header(s) still included: "
            + ", ".join(headers)
        )


def is_within(child: Path, parent: Path) -> bool:
    try:
        child.relative_to(parent)
        return True
    except ValueError:
        return False


def _contains_include(texts: list[str], header: str) -> bool:
    for text in texts:
        for _start, _end, directive in find_directives(text):
            if matched_header(directive) == header:
                return True
    return False


def _select_redirects(
    texts: list[str], *, overlay: Path, state: ConversionState
) -> tuple[Redirect, ...]:
    active: list[Redirect] = []
    for redirect in DEFAULT_REDIRECTS:
        if not _contains_include(texts, redirect.header):
            continue
        replacement = overlay / redirect.replacement
        if not replacement.is_file():
            state.add(
                ConversionIssue(
                    kind="unsupported-helper",
                    path=redirect.header,
                    message=(
                        f"{redirect.header} is present but the compatibility overlay "
                        f"does not provide {redirect.replacement}"
                    ),
                    severity="error",
                    blocking=True,
                )
            )
            continue
        active.append(redirect)
    return tuple(active)


def _mapped_path(path: Path, *, input_root: Path, stage_root: Path) -> Path:
    if is_within(path, input_root):
        return stage_root / path.relative_to(input_root)
    return path


def _unit_includes(unit: TranslationUnit, *, input_root: Path, stage_root: Path) -> list[str]:
    args: list[str] = []
    for include in unit.includes:
        mapped = _mapped_path(include.path, input_root=input_root, stage_root=stage_root)
        if include.flag == "-I":
            args.extend(["-I", str(mapped)])
        else:
            # hipify-clang exposes only -I as a first-class option. Other
            # Clang include-search flags must be forwarded to its Clang tooling
            # invocation one argument at a time.
            args.extend([f"--extra-arg={include.flag}", f"--extra-arg={mapped}"])
    return args


def _defined_names(defines: tuple[str, ...]) -> set[str]:
    return {define.split("=", 1)[0] for define in defines}


def _effective_defines(
    unit: TranslationUnit,
    *,
    request_defines: tuple[str, ...],
    extra_defines: tuple[str, ...],
    cuda_root: CudaRoot,
    cuda_version_define: bool,
) -> tuple[str, ...]:
    defines = list(unit.defines)
    for extra in request_defines:
        name = extra.split("=", 1)[0]
        defines = [item for item in defines if item.split("=", 1)[0] != name]
        defines.append(extra)
    defines.extend(extra_defines)
    if (
        cuda_version_define
        and cuda_root.version is not None
        and "CUDART_VERSION" not in _defined_names(tuple(defines))
    ):
        defines.append(f"CUDART_VERSION={cuda_root.version}")
    return tuple(defines)


def _hipify_arguments(
    unit: TranslationUnit,
    *,
    preprocessed: Path,
    overlay: Path,
    input_root: Path,
    cuda_root: CudaRoot,
    request_defines: tuple[str, ...],
    extra_defines: tuple[str, ...],
    include_dirs: tuple[Path, ...],
    cuda_version_define: bool,
    redirects: tuple[Redirect, ...],
    state: ConversionState,
) -> tuple[list[str], tuple[str, ...]]:
    defines = _effective_defines(
        unit,
        request_defines=request_defines,
        extra_defines=extra_defines,
        cuda_root=cuda_root,
        cuda_version_define=cuda_version_define,
    )
    if (
        cuda_version_define
        and cuda_root.version is not None
        and "CUDART_VERSION"
        not in _defined_names(unit.defines + request_defines + extra_defines)
    ):
        state.adapter_defines.add(f"CUDART_VERSION={cuda_root.version}")

    extra_args = [
        item
        for directory in include_dirs
        for item in ("-I", str(directory))
    ]
    extra_args.append("--skip-excluded-preprocessor-conditional-blocks")
    extra_args.extend(f"-D{define}" for define in defines)
    extra_args.extend(f"--extra-arg=-U{define}" for define in unit.undefines)
    if unit.standard:
        extra_args.append(f"--extra-arg=-std={unit.standard}")
    for forced in unit.forced_includes:
        mapped = _mapped_path(forced, input_root=input_root, stage_root=preprocessed)
        extra_args.extend(["--extra-arg=-include", f"--extra-arg={mapped}"])

    extra_args.extend(
        _unit_includes(unit, input_root=input_root, stage_root=preprocessed)
    )
    global_includes = {path.resolve() for path in include_dirs}
    if redirects and overlay.resolve() not in global_includes:
        extra_args.extend(["-I", str(overlay)])
    return extra_args, defines


def _restore_after_failure(source: Path, output: Path) -> None:
    """Restore the routed source when hipify-clang removed its output."""
    output.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, output)


def _move_generated_headers(
    *,
    preprocessed: Path,
    hipified: Path,
    preexisting_hips: set[Path],
    translated_headers: dict[Path, bytes],
    state: ConversionState,
    context: str,
) -> None:
    generated_files = set(preprocessed.rglob("*.hip")) - preexisting_hips
    for generated in sorted(generated_files):
        relative = generated.relative_to(preprocessed)
        target_relative = Path(relative.as_posix()[: -len(".hip")])
        content = generated.read_bytes()
        if relative in translated_headers:
            if translated_headers[relative] != content:
                state.add(
                    ConversionIssue(
                        kind="header-configuration-conflict",
                        path=target_relative.as_posix(),
                        message=(
                            "the same local header translated to different content "
                            f"for {context}"
                        ),
                        severity="error",
                        blocking=True,
                    )
                )
            generated.unlink(missing_ok=True)
            continue
        target = hipified / target_relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)
        translated_headers[relative] = content
        generated.unlink(missing_ok=True)


def _header_needs_translation(text: str) -> bool:
    for _start, _end, directive in find_directives(text):
        match = _INCLUDE_RE.match(directive)
        if match is None:
            continue
        header = (match.group("angle") or match.group("quoted")).lower()
        if any(header.startswith(prefix) for prefix in CUDA_API_PREFIXES):
            return True
    for name, _offset in _iter_identifiers(text):
        if name in CUDA_HEADER_IDENTIFIERS or _is_cuda_identifier(name):
            return True
    return False


def _header_configs(
    header: Path,
    *,
    units: tuple[TranslationUnit, ...],
    input_root: Path,
) -> tuple[TranslationUnit, ...]:
    """Pick the translation-unit option sets that can see a header.

    A quoted header next to its source is normally translated by
    ``--local-headers``. That mode does not translate a header reached through
    ``-I``, so headers left unchanged get standalone passes. If several
    compatible option sets reach the header, each is tried and differing output
    is a blocking conflict.
    """
    candidates: list[TranslationUnit] = []
    for unit in units:
        if not unit.translate:
            continue
        source_parent = (input_root / unit.path).parent
        visible = source_parent == header.parent or any(
            is_within(header, include.path)
            for include in unit.includes
            if include.path.is_dir()
        )
        if visible:
            candidates.append(unit)
    if not candidates:
        candidates = [unit for unit in units if unit.translate][:1]

    unique: list[TranslationUnit] = []
    seen: set[tuple[object, ...]] = set()
    for unit in candidates:
        signature = unit.signature()
        if signature in seen:
            continue
        seen.add(signature)
        unique.append(unit)
    return tuple(unique)


def _hipify_headers(
    *,
    units: tuple[TranslationUnit, ...],
    preprocessed: Path,
    hipified: Path,
    overlay: Path,
    input_root: Path,
    cuda_root: CudaRoot,
    request_defines: tuple[str, ...],
    extra_defines: tuple[str, ...],
    include_dirs: tuple[Path, ...],
    clang_args: tuple[str, ...],
    cuda_version_define: bool,
    redirects: tuple[Redirect, ...],
    preexisting_hips: set[Path],
    translated_headers: dict[Path, bytes],
    state: ConversionState,
    temp_dir: Path,
    hipify: HipifyCallable,
    stop_on_hipify_error: bool,
) -> None:
    for source in sorted(preprocessed.rglob("*")):
        if not source.is_file() or source.suffix.lower() not in HEADER_SUFFIXES:
            continue
        relative = source.relative_to(preprocessed)
        output = hipified / relative
        if output.is_file() and output.read_bytes() != source.read_bytes():
            # --local-headers already produced a translated version for a
            # translation unit. Do not overwrite it with a less-informed pass.
            continue
        try:
            text = source.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        if not _header_needs_translation(text):
            continue

        configs = _header_configs(
            input_root / relative, units=units, input_root=input_root
        )
        if not configs:
            continue
        first_content: bytes | None = None
        failures = 0
        successes = 0
        for unit in configs:
            extra_args, defines = _hipify_arguments(
                unit,
                preprocessed=preprocessed,
                overlay=overlay,
                input_root=input_root,
                cuda_root=cuda_root,
                request_defines=request_defines,
                extra_defines=extra_defines,
                include_dirs=include_dirs,
                cuda_version_define=cuda_version_define,
                redirects=redirects,
                state=state,
            )
            try:
                result = hipify(
                    source,
                    output,
                    cuda_root=cuda_root,
                    include_dirs=(),
                    local_headers=True,
                    extra_args=tuple(extra_args),
                    clang_args=clang_args,
                    temp_dir=temp_dir,
                )
            except HipifyError as error:
                failures += 1
                state.failed_headers += 1
                state.add(
                    ConversionIssue(
                        kind="hipify-header-failure",
                        path=relative.as_posix(),
                        message=str(error),
                        severity="error",
                        blocking=True,
                    )
                )
                if first_content is not None:
                    output.write_bytes(first_content)
                else:
                    _restore_after_failure(source, output)
                for generated in set(preprocessed.rglob("*.hip")) - preexisting_hips:
                    generated.unlink(missing_ok=True)
                state.logs.append(
                    f"=== header {relative.as_posix()} FAILED ===\n{error}\n"
                )
                if stop_on_hipify_error:
                    raise
                continue

            successes += 1
            content = output.read_bytes()
            if first_content is None:
                first_content = content
            elif content != first_content:
                state.add(
                    ConversionIssue(
                        kind="header-configuration-conflict",
                        path=relative.as_posix(),
                        message=(
                            "the header translated to different content for "
                            "different compile options"
                        ),
                        severity="error",
                        blocking=True,
                    )
                )
                output.write_bytes(first_content)
            else:
                output.write_bytes(first_content)

            state.logs.append(
                f"=== header {relative.as_posix()} ===\n"
                f"$ {' '.join(result.result.command)}\n"
                f"{result.result.output}\n"
            )
            _move_generated_headers(
                preprocessed=preprocessed,
                hipified=hipified,
                preexisting_hips=preexisting_hips,
                translated_headers=translated_headers,
                state=state,
                context=f"header {relative.as_posix()}",
            )

        if successes:
            state.translated_headers += 1
        state.header_records.append(
            {
                "path": relative.as_posix(),
                "configurations": len(configs),
                "effective_defines": list(defines),
                "successes": successes,
                "failures": failures,
                "status": "translated" if successes and not failures else "hipify-failed",
            }
        )


def _hipify_units(
    *,
    units: tuple[TranslationUnit, ...],
    preprocessed: Path,
    hipified: Path,
    overlay: Path,
    input_root: Path,
    cuda_root: CudaRoot,
    request_defines: tuple[str, ...],
    extra_defines: tuple[str, ...],
    include_dirs: tuple[Path, ...],
    clang_args: tuple[str, ...],
    cuda_version_define: bool,
    standalone_headers: bool,
    redirects: tuple[Redirect, ...],
    state: ConversionState,
    temp_dir: Path,
    hipify: HipifyCallable,
    stop_on_hipify_error: bool,
) -> None:
    shutil.copytree(preprocessed, hipified)
    preexisting_hips = {
        path for path in preprocessed.rglob("*.hip") if path.is_file()
    }
    translated_headers: dict[Path, bytes] = {}

    for unit in units:
        if not unit.translate:
            continue
        source = preprocessed / unit.path
        output = hipified / unit.path
        if not source.is_file():
            state.failed_units += 1
            state.add(
                ConversionIssue(
                    kind="missing-source",
                    path=unit.path.as_posix(),
                    message="compile database names a source that is absent from the copied tree",
                    severity="error",
                    blocking=True,
                )
            )
            continue

        extra_args, defines = _hipify_arguments(
            unit,
            preprocessed=preprocessed,
            overlay=overlay,
            input_root=input_root,
            cuda_root=cuda_root,
            request_defines=request_defines,
            extra_defines=extra_defines,
            include_dirs=include_dirs,
            cuda_version_define=cuda_version_define,
            redirects=redirects,
            state=state,
        )

        try:
            result = hipify(
                source,
                output,
                cuda_root=cuda_root,
                include_dirs=(),
                local_headers=True,
                extra_args=tuple(extra_args),
                clang_args=clang_args,
                temp_dir=temp_dir,
            )
        except HipifyError as error:
            state.failed_units += 1
            state.add(
                ConversionIssue(
                    kind="hipify-failure",
                    path=unit.path.as_posix(),
                    message=str(error),
                    severity="error",
                    blocking=True,
                )
            )
            state.unit_records.append(
                {**unit.as_dict(), "status": "hipify-failed", "output": None}
            )
            _restore_after_failure(source, output)
            for generated in set(preprocessed.rglob("*.hip")) - preexisting_hips:
                generated.unlink(missing_ok=True)
            state.logs.append(
                f"=== {unit.path.as_posix()} FAILED ===\n{error}\n"
            )
            if stop_on_hipify_error:
                raise
            continue

        state.translated_units += 1
        state.logs.append(
            f"=== {unit.path.as_posix()} ===\n"
            f"$ {' '.join(result.result.command)}\n"
            f"{result.result.output}\n"
        )
        state.unit_records.append(
            {
                **unit.as_dict(),
                "effective_defines": list(defines),
                "status": "translated",
                "output": unit.path.as_posix(),
            }
        )
        _move_generated_headers(
            preprocessed=preprocessed,
            hipified=hipified,
            preexisting_hips=preexisting_hips,
            translated_headers=translated_headers,
            state=state,
            context=f"translation unit {unit.path.as_posix()}",
        )

    for unit in units:
        if unit.translate:
            continue
        state.unit_records.append({**unit.as_dict(), "status": "not-a-cuda-unit"})

    if not standalone_headers:
        return

    _hipify_headers(
        units=units,
        preprocessed=preprocessed,
        hipified=hipified,
        overlay=overlay,
        input_root=input_root,
        cuda_root=cuda_root,
        request_defines=request_defines,
        extra_defines=extra_defines,
        include_dirs=include_dirs,
        clang_args=clang_args,
        cuda_version_define=cuda_version_define,
        redirects=redirects,
        preexisting_hips=preexisting_hips,
        translated_headers=translated_headers,
        state=state,
        temp_dir=temp_dir,
        hipify=hipify,
        stop_on_hipify_error=stop_on_hipify_error,
    )


def _apply_rules(
    hipified: Path,
    adapted: Path,
    state: ConversionState,
    *,
    recursive: bool = True,
) -> None:
    shutil.copytree(hipified, adapted)
    paths = adapted.rglob("*") if recursive else adapted.iterdir()
    for path in sorted(paths):
        if not path.is_file() or path.suffix.lower() not in TEXT_SUFFIXES:
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            state.add(
                ConversionIssue(
                    kind="non-utf8-source",
                    path=path.relative_to(adapted).as_posix(),
                    message="file was copied but not scanned for deterministic rules",
                )
            )
            continue
        updated, changes = apply_post_hipify_rules(text)
        if changes:
            path.write_text(updated, encoding="utf-8")
            relative = path.relative_to(adapted).as_posix()
            state.changes.extend((relative, change) for change in changes)


def _iter_identifiers(text: str):
    """Yield identifiers outside comments and literals with their offsets."""
    index = 0
    length = len(text)
    while index < length:
        ch = text[index]
        following = text[index + 1] if index + 1 < length else ""
        if ch == "/" and following == "/":
            newline = text.find("\n", index + 2)
            index = length if newline < 0 else newline + 1
            continue
        if ch == "/" and following == "*":
            end = text.find("*/", index + 2)
            index = length if end < 0 else end + 2
            continue
        if ch in ('"', "'"):
            quote = ch
            index += 1
            while index < length:
                if text[index] == "\\":
                    index += 2
                    continue
                if text[index] == quote:
                    index += 1
                    break
                index += 1
            continue
        if not _IDENTIFIER_START_RE.match(ch):
            index += 1
            continue
        end = index + 1
        while end < length and (text[end].isalnum() or text[end] == "_"):
            end += 1
        yield text[index:end], index
        index = end


def _is_cuda_identifier(name: str) -> bool:
    for prefix in CUDA_API_PREFIXES:
        if not name.startswith(prefix) or name == prefix:
            continue
        remainder = name[len(prefix) :]
        if remainder[0].isupper() or remainder[0].isdigit() or remainder[0] == "_":
            return True
    return False


def _inspect_residuals(adapted: Path, state: ConversionState) -> None:
    findings: dict[tuple[str, str, str], dict[str, object]] = {}
    for path in sorted(adapted.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in TEXT_SUFFIXES:
            continue
        relative = path.relative_to(adapted).as_posix()
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue

        for start, _end, directive in find_directives(text):
            match = _INCLUDE_RE.match(directive)
            if not match:
                continue
            header = match.group("angle") or match.group("quoted")
            lower = header.lower()
            if not any(lower.startswith(prefix) for prefix in CUDA_API_PREFIXES):
                continue
            line = text.count("\n", 0, start) + 1
            key = (relative, "residual-cuda-include", header)
            findings.setdefault(
                key,
                {
                    "line": line,
                    "message": f"CUDA-related include remains after HIPIFY: {header}",
                    "occurrences": 1,
                },
            )

        for name, offset in _iter_identifiers(text):
            kind = None
            if name in {"asm", "__asm__", "__asm"}:
                kind = "inline-assembly"
                message = "inline assembly remains and requires semantic review"
            elif _is_cuda_identifier(name):
                kind = "residual-cuda-identifier"
                message = f"CUDA identifier remains after HIPIFY: {name}"
            if kind is None:
                continue
            key = (relative, kind, name)
            if key in findings:
                findings[key]["occurrences"] = int(findings[key]["occurrences"]) + 1
                continue
            findings[key] = {
                "line": text.count("\n", 0, offset) + 1,
                "message": message,
                "occurrences": 1,
            }

    for (relative, kind, symbol), finding in sorted(findings.items()):
        state.add(
            ConversionIssue(
                kind=kind,
                path=relative,
                line=int(finding["line"]),
                symbol=symbol,
                occurrences=int(finding["occurrences"]),
                message=str(finding["message"]),
                severity="warning",
                blocking=False,
            )
        )


def _requirements(state: ConversionState, overlay: Path) -> dict[str, object]:
    features = set(state.features)
    if state.redirects:
        features.add("common-helpers")
    for _relative, change in state.changes:
        requirement = RULE_REQUIREMENTS.get(change.rule_id)
        if requirement is not None:
            features.add(requirement.feature)

    includes: set[str] = set()
    libraries: set[str] = set()
    cmake_targets: set[str] = set()
    if features & {"common-helpers", "profiler-roctx"}:
        includes.add(str(overlay))
    for feature in sorted(features):
        for requirement in RULE_REQUIREMENTS.values():
            if requirement.feature != feature:
                continue
            libraries.update(requirement.libraries)
            cmake_targets.update(requirement.cmake_targets)

    return {
        "features": sorted(features),
        "include_dirs": sorted(includes),
        "compile_definitions": sorted(state.adapter_defines),
        "libraries": sorted(libraries),
        "cmake_targets": sorted(cmake_targets),
    }


def packaged_overlay() -> Path:
    """Return the compatibility-overlay directory shipped with this package."""
    return Path(__file__).resolve().parent / "overlay"


def _route_sources(
    preprocessed: Path,
    *,
    overlay: Path,
    state: ConversionState,
    redirects: tuple[Redirect, ...] | None,
    recursive: bool,
    require_remaining: bool,
) -> tuple[Redirect, ...]:
    """Apply pre-HIPIFY include routing to every text file in the stage."""
    texts: list[str] = []
    text_paths: list[Path] = []
    paths = preprocessed.rglob("*") if recursive else preprocessed.iterdir()
    for path in sorted(paths):
        if not path.is_file() or path.suffix.lower() not in TEXT_SUFFIXES:
            continue
        try:
            texts.append(path.read_text(encoding="utf-8"))
        except UnicodeDecodeError:
            state.add(
                ConversionIssue(
                    kind="non-utf8-source",
                    path=path.relative_to(preprocessed).as_posix(),
                    message="file was copied but excluded from pre-HIPIFY routing",
                )
            )
            continue
        text_paths.append(path)

    active = (
        _select_redirects(texts, overlay=overlay, state=state)
        if redirects is None
        else redirects
    )
    state.redirects = active
    updated_texts: list[str] = []
    for path, text in zip(text_paths, texts):
        updated, changes = apply_redirects(text, active)
        updated_texts.append(updated)
        if not changes:
            continue
        path.write_text(updated, encoding="utf-8")
        relative = path.relative_to(preprocessed).as_posix()
        state.changes.extend((relative, change) for change in changes)
        for change in changes:
            state.redirect_hits.append(
                {
                    "file": relative,
                    "header": change.before,
                    "replacement": change.after,
                }
            )

    if require_remaining:
        remaining = remaining_redirect_headers(updated_texts, active)
        if remaining:
            raise RedirectValidationError(remaining)
    return active


def run_conversion(
    request: ConversionRequest,
    *,
    state: ConversionState | None = None,
) -> ConversionResult:
    """Run every source-conversion stage on an already-discovered tree."""
    active = state if state is not None else ConversionState()
    redirects = _route_sources(
        request.preprocessed,
        overlay=request.overlay,
        state=active,
        redirects=request.redirects,
        recursive=request.recursive,
        require_remaining=request.require_remaining_redirects,
    )

    # A source outside the compile database is still copied but cannot safely
    # be translated with guessed options. Surface it instead of silently
    # leaving CUDA code in the output tree.
    if request.compile_database:
        selected = {unit.path for unit in request.units}
        for relative in active.copied_files:
            candidate = request.input_root / relative
            if (
                candidate.suffix.lower() in CUDA_SOURCE_SUFFIXES
                and Path(relative) not in selected
            ):
                active.add(
                    ConversionIssue(
                        kind="source-not-in-compile-database",
                        path=relative,
                        message=(
                            "CUDA source is not in the compile database and was not "
                            "translated"
                        ),
                        severity="warning",
                        blocking=False,
                    )
                )

    try:
        _hipify_units(
            units=request.units,
            preprocessed=request.preprocessed,
            hipified=request.hipified,
            overlay=request.overlay,
            input_root=request.input_root,
            cuda_root=request.cuda_root,
            request_defines=request.request_defines,
            extra_defines=request.extra_defines,
            include_dirs=request.include_dirs,
            clang_args=request.clang_args,
            cuda_version_define=request.cuda_version_define,
            standalone_headers=request.standalone_headers,
            redirects=redirects,
            state=active,
            temp_dir=request.temp_dir,
            hipify=request.hipify,
            stop_on_hipify_error=request.stop_on_hipify_error,
        )
    except HipifyError as error:
        if request.stop_on_hipify_error:
            raise
        active.add(
            ConversionIssue(
                kind="hipify-failure",
                message=str(error),
                severity="error",
                blocking=True,
            )
        )

    filter_stage = request.hipified if request.hipified.is_dir() else request.preprocessed
    _apply_rules(filter_stage, request.adapted, active, recursive=request.recursive)
    if request.inspect_residuals:
        _inspect_residuals(request.adapted, active)
    requirements = _requirements(active, request.overlay)
    return ConversionResult(
        state=active,
        redirects=redirects,
        requirements=requirements,
    )

