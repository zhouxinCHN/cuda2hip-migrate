"""Data models and path helpers shared by the conversion stages."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from .cuda_root import CudaRoot
from .hipify import HipifyResult, hipify_source
from .redirects import Redirect
from .rules import RuleChange

HipifyCallable = Callable[..., HipifyResult]

TEXT_SUFFIXES = frozenset(
    {".cu", ".c", ".cpp", ".cxx", ".cc", ".cuh", ".h", ".hpp", ".hh", ".inl", ".ipp"}
)
TRANSLATABLE_SUFFIXES = frozenset({".cu", ".c", ".cpp", ".cxx", ".cc"})
HEADER_SUFFIXES = TEXT_SUFFIXES - TRANSLATABLE_SUFFIXES
CUDA_SOURCE_SUFFIXES = frozenset({".cu", ".cuh"})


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
