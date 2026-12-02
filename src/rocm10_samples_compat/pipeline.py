"""End-to-end migration pipeline for one CUDA Samples v12.9 sample.

The pipeline is a fixed sequence of stages, each of which writes its own
directory so that the input, the HIPIFY output and the adapted source remain
separately auditable:

    source/        verbatim copy of the pinned sample directory
    preprocessed/  after pre-HIPIFY include routing
    hipified/      after hipify-clang
    adapted/       after deterministic post-HIPIFY rules

A stage that cannot complete stops the pipeline and records which acceptance
level was never reached. Nothing is retried, guessed or patched by hand.
"""

from __future__ import annotations

import json
import shlex
import shutil
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from . import environment
from .checkout import Checkout, sample_directory
from .conversion import (
    ConversionRequest,
    ConversionState,
    RedirectValidationError,
    TranslationUnit,
    packaged_overlay,
    run_conversion,
)
from .cuda_root import CudaRoot, resolve_cuda_root
from .hipify import HipifyError
from .process import run_logged, unified_diff
from .redirects import (
    DEFAULT_REDIRECTS,
    RULE_ID as REDIRECT_RULE_ID,
    Redirect,
    matched_header,
)
from .rules import RULE_IDS, RuleChange, rule_hits
from .sample_case import attach_case_evidence
from .spec import ADAPTATION_DEFINES, SampleSpec
from .stages import environment_limitations, hipcc_command, write_evidence_json
from .workspace import (
    WorkspaceError,
    temp_environment,
    temp_root as workspace_temp_root,
)

STAGES = ("source", "preprocessed", "hipified", "adapted")

#: Compiler arguments that exist only to make hipify-clang's re-parse of its
#: own output succeed. See ``overlay/rocm10_compat/parse_support.h``: the
#: re-parse runs in HIP mode, where the CUDA umbrella header no longer supplies
#: the host libc declarations the CUDA build relied on.
PARSE_SUPPORT_ARGS: tuple[str, ...] = ("-include", "rocm10_compat/parse_support.h")
TEXT_SUFFIXES = frozenset({".cu", ".cpp", ".c", ".cuh", ".h", ".hpp"})
HIPIFY_SUFFIXES = frozenset({".cu", ".cpp", ".c"})
BUILD_SUFFIXES = frozenset({".cu", ".cpp", ".c"})


class StageError(RuntimeError):
    """A pipeline stage failed; the acceptance level it blocked is recorded."""

    def __init__(
        self,
        stage: str,
        level: str,
        message: str,
        *,
        tail: str = "",
    ) -> None:
        super().__init__(message)
        self.stage = stage
        self.level = level
        self.tail = tail


@dataclass(frozen=True)
class SampleRun:
    sample: str
    status: str
    evidence: dict[str, object]
    directory: Path

    @property
    def c1(self) -> bool:
        return bool(self.evidence["build"]["c1"])  # type: ignore[index]

    @property
    def c2(self) -> bool:
        return bool(self.evidence["run"]["c2"])  # type: ignore[index]

    @property
    def c3(self) -> bool:
        return bool(self.evidence["c3"]["passed"])  # type: ignore[index]


def overlay_directory() -> Path:
    """Return the packaged Common helper overlay directory."""
    return packaged_overlay()


def _stage_dir(root: Path, stage: str) -> Path:
    directory = root / stage
    if directory.exists():
        shutil.rmtree(directory)
    directory.mkdir(parents=True)
    return directory


def _clear_stage(root: Path, stage: str) -> None:
    """Remove a stage directory so the shared core can create it atomically."""
    directory = root / stage
    if directory.exists():
        shutil.rmtree(directory)


def _copy_sources(sample_dir: Path, destination: Path) -> list[str]:
    copied: list[str] = []
    for path in sorted(sample_dir.iterdir()):
        if not path.is_file() or path.suffix.lower() not in TEXT_SUFFIXES:
            continue
        shutil.copy2(path, destination / path.name)
        copied.append(path.name)
    if not copied:
        raise StageError("source", "C1", f"no compilable sources in {sample_dir}")
    return copied


def _include_dirs_from_flags(arguments: list[str]) -> tuple[Path, ...]:
    """Extract explicit include directories from a compiler wrapper's flags."""
    directories: list[Path] = []
    index = 0
    while index < len(arguments):
        argument = arguments[index]
        value: str | None = None
        if argument.startswith("-I") and len(argument) > 2:
            value = argument[2:]
        elif argument in ("-I", "-isystem") and index + 1 < len(arguments):
            index += 1
            value = arguments[index]
        if value:
            path = Path(value)
            if path not in directories:
                directories.append(path)
        index += 1
    return tuple(directories)


def _compiler_include_dirs(spec: SampleSpec) -> tuple[Path, ...]:
    """Make wrapper-provided headers, notably MPI, visible to hipify-clang."""
    if spec.compiler == "hipcc":
        return ()
    result = run_logged([spec.compiler, "--showme:compile"], timeout=30)
    if result.returncode != 0:
        raise StageError(
            "hipify",
            "C1",
            f"{spec.compiler} could not report its compile options",
            tail=result.tail,
        )
    return _include_dirs_from_flags(shlex.split(result.stdout))


def _build_command(
    spec: SampleSpec,
    *,
    checkout: Checkout,
    arch: str,
    architectures: tuple[str, ...],
    adapted: Path,
    sources: list[str],
    binary: Path,
) -> list[str]:
    """Return the hipcc command line for one sample build."""
    # A multi-device sample launches on every device it enumerates, so its binary
    # must carry a code object per device architecture; otherwise the launch on a
    # device whose ISA is absent fails (hipErrorInvalidKernelFile) and the sample
    # reads stale results. Everything else builds for the target architecture
    # only, which is what the recorded evidence is for.
    build_architectures = architectures if spec.all_device_architectures else (arch,)

    return hipcc_command(
        compiler=spec.compiler,
        architectures=build_architectures,
        flags=(("-fgpu-rdc",) if spec.separable_compilation else ()),
        defines=ADAPTATION_DEFINES,
        trailing_flags=spec.extra_flags,
        include_dirs=(checkout.common, overlay_directory(), adapted),
        sources=sources,
        binary=binary,
        libraries=spec.libraries,
    )


def _build_sources(adapted: Path, spec: SampleSpec) -> list[str]:
    """Select exactly the executable sources declared by the sample spec.

    Runtime-compiled kernels and Driver-API module inputs also live in the sample
    directory, but they are not executable translation units. Building every
    discovered source can therefore compile dead CUDA/PTX paths or link a module
    kernel into the host binary unnecessarily.
    """
    available = {
        path.name
        for path in adapted.iterdir()
        if path.is_file() and path.suffix.lower() in BUILD_SUFFIXES
    }
    missing = [name for name in spec.sources if name not in available]
    if missing:
        raise StageError("build", "C1", f"adapted tree is missing source(s): {missing}")
    return sorted(spec.sources)


def _build(
    adapted: Path,
    *,
    spec: SampleSpec,
    checkout: Checkout,
    arch: str,
    architectures: tuple[str, ...],
    work: Path,
    temp_root: Path,
) -> tuple[list[str], Path, str]:
    sources = _build_sources(adapted, spec)

    binary = work / spec.name
    command = _build_command(
        spec,
        checkout=checkout,
        arch=arch,
        architectures=architectures,
        adapted=adapted,
        sources=sources,
        binary=binary,
    )
    build_env = temp_environment(temp_root / "hipcc")
    if spec.compiler == "mpicxx":
        # The MPI wrapper supplies the implementation's include/link flags while
        # hipcc remains the actual host and device compiler.
        build_env["OMPI_CXX"] = "hipcc"
    result = run_logged(
        command,
        cwd=adapted,
        env=build_env,
    )
    log = work / "build.log"
    log.write_text(
        "$ " + " ".join(command) + "\n\n" + result.stdout + result.stderr,
        encoding="utf-8",
    )
    if result.returncode != 0:
        raise StageError(
            "build", "C1", f"{spec.compiler} exited {result.returncode}", tail=result.tail
        )
    if not binary.is_file():
        raise StageError("build", "C1", "hipcc reported success but produced no binary")
    return command, binary, str(log)


def _build_module_objects(
    adapted: Path,
    *,
    spec: SampleSpec,
    checkout: Checkout,
    arch: str,
    work: Path,
    temp_root: Path,
) -> list[dict[str, object]]:
    """Build each declared device code object into ``<work>/modules``.

    A Driver-API sample reads a module image from disk at run time. The CUDA
    build makes it with ``nvcc -fatbin``; ``hipcc --genco`` produces the
    equivalent code object. The file name is the sample's choice, so it comes
    from the spec rather than from the build.
    """
    built: list[dict[str, object]] = []
    if not spec.module_objects:
        return built

    modules = work / "modules"
    modules.mkdir(exist_ok=True)
    for obj in spec.module_objects:
        source = adapted / obj.source
        if not source.is_file():
            raise StageError(
                "build", "C1", f"module object source {obj.source!r} is missing"
            )
        destination = modules / obj.output
        command = [
            "hipcc",
            "-O3",
            "--offload-arch=" + arch,
            "--genco",
            "-I",
            str(checkout.common),
            "-I",
            str(overlay_directory()),
            "-I",
            str(adapted),
            obj.source,
            "-o",
            str(destination),
        ]
        result = run_logged(
            command,
            cwd=adapted,
            env=temp_environment(temp_root / "genco"),
        )
        log = work / f"genco-{obj.output}.log"
        log.write_text(
            "$ " + " ".join(command) + "\n\n" + result.stdout + result.stderr,
            encoding="utf-8",
        )
        if result.returncode != 0 or not destination.is_file():
            raise StageError(
                "build",
                "C1",
                f"hipcc --genco failed for {obj.source} (exit {result.returncode})",
                tail=result.tail,
            )
        built.append(
            {
                "source": obj.source,
                "output": obj.output,
                "command": command,
                "log": str(log),
            }
        )
    return built


def _copy_data_dirs(spec: SampleSpec, sample_dir: Path, run_dir: Path) -> None:
    """Copy each declared sample data directory into the run directory.

    Samples that read input files look them up relative to the executable and
    the working directory. The pipeline runs the binary from a dedicated run
    directory, so the sample's ``data/`` tree has to be placed there. A
    declared directory that does not exist is a spec error, matching the
    redirect rule: configuration that silently matches nothing is a failure,
    not a warning.
    """
    for name in spec.data_dirs:
        source = sample_dir / name
        if not source.is_dir():
            raise StageError(
                "run", "C2", f"declared data directory {name!r} is missing from {sample_dir}"
            )
        shutil.copytree(source, run_dir / name, dirs_exist_ok=True)


def _copy_module_objects(spec: SampleSpec, work: Path, run_dir: Path) -> None:
    """Place each built code object where the sample looks for it.

    The sample resolves its module image relative to the working directory, and
    the pipeline runs the binary from the run directory.
    """
    for obj in spec.module_objects:
        source = work / "modules" / obj.output
        if not source.is_file():
            raise StageError(
                "run", "C2", f"code object {obj.output!r} was not built"
            )
        shutil.copy2(source, run_dir / obj.output)


def _run(
    binary: Path,
    *,
    spec: SampleSpec,
    sample_dir: Path,
    work: Path,
    temp_root: Path,
) -> tuple[list[str], int, str, Path]:
    run_dir = work / "run"
    run_dir.mkdir(exist_ok=True)
    _copy_data_dirs(spec, sample_dir, run_dir)
    _copy_module_objects(spec, work, run_dir)
    command = [*spec.run_launcher, str(binary), *spec.run_args]
    result = run_logged(
        command,
        cwd=run_dir,
        timeout=spec.timeout_seconds,
        env=temp_environment(temp_root / "run"),
    )
    log = work / "run.log"
    log.write_text(result.output + "\n", encoding="utf-8")
    return command, result.returncode, result.output, log


def _classify(changes: list[RuleChange], redirect_changes: list[RuleChange]) -> str:
    if changes:
        return "rule-fixed"
    if redirect_changes:
        return "rule-fixed"
    return "hipify-direct"


def _merge_changes(changes: list[RuleChange]) -> list[dict[str, object]]:
    return [change.as_dict() for change in changes]


def _judge(spec: SampleSpec, exit_code: int, output: str) -> tuple[bool, bool, bool]:
    """Return (c2, c3, marker_present) for one finished run."""
    c2 = exit_code == 0
    marker_present = (
        spec.c3_mode == "marker"
        and spec.c3_marker is not None
        and spec.c3_marker in output
    )
    c3 = c2 and (marker_present if spec.c3_mode == "marker" else True)
    return c2, c3, marker_present


def _initial_evidence(
    spec: SampleSpec,
    *,
    checkout: Checkout,
    cuda_root: CudaRoot,
    sample_temp: Path,
    arch: str,
    redirects: tuple[Redirect, ...],
) -> dict[str, object]:
    """Return the evidence skeleton every sample run starts from."""
    evidence: dict[str, object] = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "sample": spec.name,
        "sample_path": spec.path,
        "spec": spec.as_dict(),
        "cuda_samples": {"tag": checkout.tag, "commit": checkout.commit},
        "environment": environment.evidence_environment(),
        "cuda_root": cuda_root.as_dict(),
        "workspace": {"temp_root": str(sample_temp)},
        "arch": arch,
        "redirects": {
            "declared": [
                {
                    "header": redirect.header,
                    "replacement": redirect.replacement,
                    "optional": redirect.optional,
                }
                for redirect in redirects
            ],
            "hits": [],
        },
        "rules": {"registry": list(RULE_IDS), "hits": {}},
        "conversion": {"status": "not-run"},
        "build": {"c1": False},
        "run": {"c2": False},
        "c3": {"mode": spec.c3_mode, "marker": spec.c3_marker, "passed": False},
        "status": "blocked",
        "blocked_at": None,
        "limitations": environment_limitations(cuda_root),
    }
    return evidence


def run_sample(
    spec: SampleSpec,
    checkout: Checkout,
    *,
    artifacts_root: Path,
    redirects: tuple[Redirect, ...] = DEFAULT_REDIRECTS,
    arch: str | None = None,
) -> SampleRun:
    """Run one sample through every stage and return its evidence."""
    work = (artifacts_root / spec.name).resolve()
    work.mkdir(parents=True, exist_ok=True)
    sample_dir = sample_directory(checkout, spec.path)
    try:
        sample_temp = workspace_temp_root(artifacts_root, spec.name)
    except WorkspaceError as error:
        raise StageError("workspace", "C1", str(error)) from error

    cuda_root = resolve_cuda_root(work)
    reported_architectures = environment.gfx_architectures()
    reported_arch = arch or (
        reported_architectures[0] if reported_architectures else None
    )
    if not reported_arch:
        raise StageError("build", "C1", "rocminfo reported no gfx architecture")
    evidence = _initial_evidence(
        spec,
        checkout=checkout,
        cuda_root=cuda_root,
        sample_temp=sample_temp,
        arch=reported_arch,
        redirects=redirects,
    )

    try:
        source_stage = _stage_dir(work, "source")
        _copy_sources(sample_dir, source_stage)

        preprocessed = _stage_dir(work, "preprocessed")
        for path in sorted(source_stage.iterdir()):
            shutil.copy2(path, preprocessed / path.name)

        _clear_stage(work, "hipified")
        _clear_stage(work, "adapted")
        units = tuple(
            TranslationUnit(Path(path.name))
            for path in sorted(preprocessed.iterdir())
            if path.is_file() and path.suffix.lower() in HIPIFY_SUFFIXES
        )
        state = ConversionState()
        try:
            run_conversion(
                ConversionRequest(
                    input_root=sample_dir,
                    preprocessed=preprocessed,
                    hipified=work / "hipified",
                    adapted=work / "adapted",
                    overlay=overlay_directory(),
                    cuda_root=cuda_root,
                    units=units,
                    temp_dir=sample_temp / "hipify",
                    redirects=redirects,
                    require_remaining_redirects=True,
                    recursive=False,
                    extra_defines=ADAPTATION_DEFINES,
                    # The ROCm include directory is deliberately absent:
                    # hipify-clang defines __HIP_PLATFORM_NVIDIA__, so making
                    # HIP headers reachable during translation selects HIP's
                    # NVIDIA shim and fails. The overlay header is parse-safe
                    # without them (see its __HIPCC__ branch), and hipcc finds
                    # HIP headers on its own.
                    #
                    # The source directory is absent too: a quoted local header
                    # such as scalarProd_kernel.cuh resolves relative to its
                    # source file, and putting the source directory on the
                    # include path makes hipify-clang parse the translation
                    # unit as a local header and fail.
                    include_dirs=(
                        checkout.common,
                        overlay_directory(),
                        *_compiler_include_dirs(spec),
                    ),
                    clang_args=PARSE_SUPPORT_ARGS
                    + (("-fgpu-rdc",) if spec.separable_compilation else ()),
                    standalone_headers=False,
                    cuda_version_define=False,
                    inspect_residuals=False,
                    stop_on_hipify_error=True,
                ),
                state=state,
            )
        except RedirectValidationError as error:
            raise StageError("redirect", "C1", str(error)) from error

        redirect_changes = [
            change for _relative, change in state.changes
            if change.rule_id == REDIRECT_RULE_ID
        ]
        rule_changes = [
            change for _relative, change in state.changes
            if change.rule_id != REDIRECT_RULE_ID
        ]
        if redirect_changes:
            (work / "redirects.json").write_text(
                json.dumps(_merge_changes(redirect_changes), indent=2), encoding="utf-8"
            )
        matched = sorted(
            {
                header
                for header in (matched_header(change.before) for change in redirect_changes)
                if header is not None
            }
        )
        evidence["redirects"]["hits"] = [{"header": header} for header in matched]  # type: ignore[index]

        hipified = work / "hipified"
        for name in spec.sources:
            before = (preprocessed / name).read_text(encoding="utf-8")
            after = (hipified / name).read_text(encoding="utf-8")
            diff = unified_diff(before, after, f"preprocessed/{name}", f"hipified/{name}")
            if diff:
                with (work / "hipify.diff").open("a", encoding="utf-8") as handle:
                    handle.write(diff)

        adapted = work / "adapted"
        if rule_changes:
            (work / "rules.json").write_text(
                json.dumps(_merge_changes(rule_changes), indent=2), encoding="utf-8"
            )
        evidence["rules"]["hits"] = rule_hits(rule_changes)  # type: ignore[index]
        evidence["conversion"] = {"status": "passed"}

        command, binary, build_log = _build(
            adapted,
            spec=spec,
            checkout=checkout,
            arch=reported_arch,
            # An explicit --arch is a deliberate override and stays the only
            # target; otherwise a multi-device spec builds for every enumerated
            # architecture.
            architectures=(reported_arch,) if arch else reported_architectures,
            work=work,
            temp_root=sample_temp,
        )
        module_objects = _build_module_objects(
            adapted,
            spec=spec,
            checkout=checkout,
            arch=reported_arch,
            work=work,
            temp_root=sample_temp,
        )
        evidence["build"] = {
            "c1": True,
            "command": command,
            "log": build_log,
            "module_objects": module_objects,
        }

    except HipifyError as error:
        evidence["blocked_at"] = "hipify"
        evidence["hipify_error"] = str(error)
        evidence["conversion"] = {"status": "failed"}
        evidence["status"] = "blocked"
        _write_sample_evidence(work, spec, evidence)
        return SampleRun(spec.name, "blocked", evidence, work)
    except StageError as error:
        evidence["blocked_at"] = error.level if error.stage == "build" else error.stage
        evidence["stage_error"] = {"stage": error.stage, "message": str(error), "tail": error.tail}
        if error.stage == "build":
            evidence["build"] = {
                "c1": False,
                "log": str(work / "build.log"),
                "tail": error.tail,
            }
        else:
            evidence["conversion"] = {
                "status": "blocked" if error.stage == "source" else "failed"
            }
        _write_sample_evidence(work, spec, evidence)
        return SampleRun(spec.name, "blocked", evidence, work)

    try:
        run_command, exit_code, output, run_log = _run(
            binary,
            spec=spec,
            sample_dir=sample_dir,
            work=work,
            temp_root=sample_temp,
        )
    except Exception as error:  # noqa: BLE001 - a crash must still produce evidence
        evidence["run"] = {"c2": False, "error": str(error), "log": str(work / "run.log")}
        evidence["blocked_at"] = "C2"
        _write_sample_evidence(work, spec, evidence)
        return SampleRun(spec.name, "blocked", evidence, work)

    c2, c3, marker_present = _judge(spec, exit_code, output)
    evidence["run"] = {
        "c2": c2,
        "exit_code": exit_code,
        "command": run_command,
        "log": str(run_log),
    }
    evidence["c3"] = {
        "mode": spec.c3_mode,
        "marker": spec.c3_marker,
        "marker_present": marker_present,
        "passed": c3,
    }
    evidence["status"] = _classify(rule_changes, redirect_changes)
    if not c2:
        evidence["blocked_at"] = "C2"
        evidence["status"] = "blocked"
    elif not c3:
        evidence["blocked_at"] = "C3"
        evidence["status"] = "blocked"

    _write_sample_evidence(work, spec, evidence)
    return SampleRun(spec.name, str(evidence["status"]), evidence, work)


def _write_sample_evidence(
    work: Path, spec: SampleSpec, evidence: dict[str, object]
) -> None:
    """Attach the normalized result before writing the compatibility evidence."""
    attach_case_evidence(spec, evidence)
    _write_evidence(work, evidence)


def _write_evidence(work: Path, evidence: dict[str, object]) -> None:
    write_evidence_json(work / "evidence.json", evidence)
