"""Per-sample build and acceptance specs.

A spec is the only place that knows how one sample is compiled, run and
accepted. Everything else in the pipeline is generic. Specs live in package data
so that a spec cannot drift away from the manifest it belongs to.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from importlib.resources import files
from pathlib import Path

SPEC_PACKAGE = "rocm10_samples_compat.data.specs"
SPEC_SUFFIX = ".json"

C3_MODES = ("marker", "exit-status")

#: CUDA 12.9 preprocessor semantics.
#:
#: HIPIFY leaves skipped conditional blocks in its output verbatim. A block
#: guarded by ``#if CUDART_VERSION < 5000`` would therefore become *active*
#: under hipcc, because HIP does not define CUDART_VERSION and an undefined
#: identifier evaluates to 0. Defining the CUDA baseline value keeps every
#: conditional branch in the same state it has in the CUDA build.
ADAPTATION_DEFINES: tuple[str, ...] = ("CUDART_VERSION=12090",)


class SpecError(RuntimeError):
    """A sample spec is missing or invalid."""


@dataclass(frozen=True)
class ModuleObject:
    """A device code object a sample loads at run time.

    Driver-API samples read a module image from disk and pass its bytes to
    ``hipModuleLoadData``/``hipModuleLoad``. The CUDA build produces that image
    with ``nvcc -fatbin``; HIP's equivalent is a code object built with
    ``hipcc --genco``. ``output`` is the file name the sample expects, because
    the sample, not the build, decides what to look for.
    """

    source: str
    output: str

    def as_dict(self) -> dict[str, str]:
        return {"source": self.source, "output": self.output}


@dataclass(frozen=True)
class SampleSpec:
    name: str
    path: str
    sources: tuple[str, ...]
    libraries: tuple[str, ...]
    run_args: tuple[str, ...]
    timeout_seconds: int
    c3_mode: str
    c3_marker: str | None
    data_dirs: tuple[str, ...]
    separable_compilation: bool
    module_objects: tuple[ModuleObject, ...]
    extra_flags: tuple[str, ...]
    all_device_architectures: bool
    notes: str
    compiler: str = "hipcc"
    run_launcher: tuple[str, ...] = ()

    def as_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "path": self.path,
            "sources": list(self.sources),
            "libraries": list(self.libraries),
            "run_args": list(self.run_args),
            "timeout_seconds": self.timeout_seconds,
            "data_dirs": list(self.data_dirs),
            "separable_compilation": self.separable_compilation,
            "module_objects": [obj.as_dict() for obj in self.module_objects],
            "extra_flags": list(self.extra_flags),
            "all_device_architectures": self.all_device_architectures,
            "compiler": self.compiler,
            "run_launcher": list(self.run_launcher),
            "c3_mode": self.c3_mode,
            "c3_marker": self.c3_marker,
            "notes": self.notes,
        }


def spec_names() -> tuple[str, ...]:
    root = files(SPEC_PACKAGE)
    return tuple(
        sorted(
            entry.name[: -len(SPEC_SUFFIX)]
            for entry in root.iterdir()
            if entry.is_file() and entry.name.endswith(SPEC_SUFFIX)
        )
    )


def load_spec(name: str) -> SampleSpec:
    available = spec_names()
    if name not in available:
        raise SpecError(
            f"no spec for sample {name!r}; available: {', '.join(available) or '<none>'}"
        )
    resource = files(SPEC_PACKAGE).joinpath(name + SPEC_SUFFIX)
    data = json.loads(resource.read_text(encoding="utf-8"))
    return _validate(name, data)


def _validate(name: str, data: dict[str, object]) -> SampleSpec:
    if data.get("schema_version") != 1:
        raise SpecError(f"{name}: unsupported spec schema")
    if data.get("name") != name:
        raise SpecError(f"{name}: spec name field does not match its file name")

    path = data.get("path")
    if not isinstance(path, str) or not path:
        raise SpecError(f"{name}: path must be a non-empty string")

    sources = data.get("sources")
    if not isinstance(sources, list) or not sources or not all(
        isinstance(item, str) and item for item in sources
    ):
        raise SpecError(f"{name}: sources must be a non-empty list of file names")

    libraries = data.get("libraries", [])
    if not isinstance(libraries, list) or not all(isinstance(item, str) for item in libraries):
        raise SpecError(f"{name}: libraries must be a list of strings")

    run_args = data.get("run", {}).get("args", [])
    if not isinstance(run_args, list) or not all(isinstance(item, str) for item in run_args):
        raise SpecError(f"{name}: run.args must be a list of strings")
    run_launcher = data.get("run", {}).get("launcher", [])
    if not isinstance(run_launcher, list) or not all(
        isinstance(item, str) and item for item in run_launcher
    ):
        raise SpecError(f"{name}: run.launcher must be a list of non-empty strings")
    timeout = data.get("run", {}).get("timeout_seconds", 300)
    if not isinstance(timeout, int) or timeout <= 0:
        raise SpecError(f"{name}: run.timeout_seconds must be a positive integer")

    c3 = data.get("c3", {})
    if not isinstance(c3, dict):
        raise SpecError(f"{name}: c3 must be an object")
    mode = c3.get("mode")
    if mode not in C3_MODES:
        raise SpecError(f"{name}: c3.mode must be one of {C3_MODES}")
    marker = c3.get("marker")
    if mode == "marker" and (not isinstance(marker, str) or not marker):
        raise SpecError(f"{name}: c3.marker is required when mode is 'marker'")
    if mode == "exit-status" and marker is not None:
        raise SpecError(f"{name}: c3.marker must be absent when mode is 'exit-status'")

    data_dirs = data.get("run", {}).get("data_dirs", [])
    if not isinstance(data_dirs, list) or not all(
        isinstance(item, str) and item for item in data_dirs
    ):
        raise SpecError(f"{name}: run.data_dirs must be a list of names")
    for directory in data_dirs:
        # A declared data directory is copied into the run directory, so it must
        # stay inside the sample. Reject anything that could escape it.
        if Path(directory).is_absolute() or ".." in Path(directory).parts:
            raise SpecError(
                f"{name}: run.data_dirs entry {directory!r} must be relative and stay inside the sample"
            )

    compiler = data.get("build", {}).get("compiler", "hipcc")
    if compiler not in ("hipcc", "mpicxx"):
        raise SpecError(f"{name}: build.compiler must be 'hipcc' or 'mpicxx'")

    separable_compilation = data.get("build", {}).get("separable_compilation", False)
    if not isinstance(separable_compilation, bool):
        raise SpecError(f"{name}: build.separable_compilation must be a boolean")

    raw_objects = data.get("build", {}).get("module_objects", [])
    if not isinstance(raw_objects, list):
        raise SpecError(f"{name}: build.module_objects must be a list")
    module_objects: list[ModuleObject] = []
    for entry in raw_objects:
        if not isinstance(entry, dict):
            raise SpecError(f"{name}: build.module_objects entries must be objects")
        source = entry.get("source")
        output = entry.get("output")
        if not isinstance(source, str) or not source:
            raise SpecError(f"{name}: build.module_objects entry needs a source")
        if not isinstance(output, str) or not output:
            raise SpecError(f"{name}: build.module_objects entry needs an output")
        for label, value in (("source", source), ("output", output)):
            relative = Path(value)
            if relative.is_absolute() or ".." in relative.parts:
                raise SpecError(
                    f"{name}: build.module_objects {label} {value!r} must stay inside the sample"
                )
        module_objects.append(ModuleObject(source=source, output=output))

    raw_flags = data.get("build", {}).get("extra_flags", [])
    if not isinstance(raw_flags, list):
        raise SpecError(f"{name}: build.extra_flags must be a list")
    extra_flags: list[str] = []
    for flag in raw_flags:
        # One argv token each: a spec must not be able to smuggle a second
        # argument, an environment assignment or a shell metacharacter into the
        # hipcc command line.
        if not isinstance(flag, str) or not flag.startswith("-") or any(
            character.isspace() for character in flag
        ):
            raise SpecError(
                f"{name}: build.extra_flags entry {flag!r} must be a single flag starting with '-'"
            )
        extra_flags.append(flag)

    all_device_architectures = data.get("build", {}).get(
        "all_device_architectures", False
    )
    if not isinstance(all_device_architectures, bool):
        raise SpecError(f"{name}: build.all_device_architectures must be a boolean")

    notes = data.get("notes", "")
    if not isinstance(notes, str):
        raise SpecError(f"{name}: notes must be a string")

    return SampleSpec(
        name=name,
        path=path,
        sources=tuple(sources),
        libraries=tuple(libraries),
        run_args=tuple(run_args),
        timeout_seconds=timeout,
        c3_mode=mode,
        c3_marker=marker,
        data_dirs=tuple(data_dirs),
        separable_compilation=separable_compilation,
        module_objects=tuple(module_objects),
        extra_flags=tuple(extra_flags),
        all_device_architectures=all_device_architectures,
        notes=notes,
        compiler=compiler,
        run_launcher=tuple(run_launcher),
    )
