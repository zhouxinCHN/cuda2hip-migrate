"""Tests for how a spec's declared data directories reach the run directory.

Samples such as ``simpleTexture`` read input files relative to the working
directory. The pipeline runs every binary from ``<artifacts>/<sample>/run``, so
the data tree has to be copied there, and a declared-but-missing directory must
fail instead of being skipped.
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from rocm10_samples_compat.checkout import Checkout
from rocm10_samples_compat.pipeline import (
    StageError,
    _build_command,
    _build_sources,
    _copy_data_dirs,
    _copy_module_objects,
    _include_dirs_from_flags,
    _initial_evidence,
    _judge,
    _run,
)
from rocm10_samples_compat.spec import ModuleObject, SampleSpec


def _spec(
    data_dirs: tuple[str, ...] = (),
    module_objects: tuple[ModuleObject, ...] = (),
    extra_flags: tuple[str, ...] = (),
    all_device_architectures: bool = False,
    compiler: str = "hipcc",
    run_launcher: tuple[str, ...] = (),
) -> SampleSpec:
    return SampleSpec(
        name="demo",
        path="0_Introduction/demo",
        sources=("demo.cu",),
        libraries=(),
        run_args=(),
        timeout_seconds=30,
        c3_mode="exit-status",
        c3_marker=None,
        data_dirs=data_dirs,
        separable_compilation=False,
        module_objects=module_objects,
        extra_flags=extra_flags,
        all_device_architectures=all_device_architectures,
        notes="",
        compiler=compiler,
        run_launcher=run_launcher,
    )


def _checkout(root: Path) -> Checkout:
    return Checkout(root=root, commit="0" * 40, tag="v12.9")


def _command(spec: SampleSpec, architectures: tuple[str, ...] = ("gfx1201",)) -> list[str]:
    with tempfile.TemporaryDirectory() as root:
        root_path = Path(root)
        return _build_command(
            spec,
            checkout=_checkout(root_path / "checkout"),
            arch="gfx1201",
            architectures=architectures,
            adapted=root_path / "adapted",
            sources=["demo.cu"],
            binary=root_path / "demo",
        )


class JudgeTests(unittest.TestCase):
    def _s(self, mode: str, marker: str | None) -> SampleSpec:
        import dataclasses

        return dataclasses.replace(_spec(), c3_mode=mode, c3_marker=marker)

    def test_marker_mode_needs_exit_zero_and_marker(self) -> None:
        spec = self._s("marker", "PASSED")
        self.assertEqual(_judge(spec, 0, "Test PASSED"), (True, True, True))
        self.assertEqual(_judge(spec, 0, "nothing"), (True, False, False))
        self.assertEqual(_judge(spec, 1, "Test PASSED"), (False, False, True))

    def test_exit_status_mode_needs_only_exit_zero(self) -> None:
        spec = self._s("exit-status", None)
        self.assertEqual(_judge(spec, 0, ""), (True, True, False))
        self.assertEqual(_judge(spec, 3, ""), (False, False, False))


class InitialEvidenceTests(unittest.TestCase):
    def test_skeleton_is_blocked_until_stages_pass(self) -> None:
        from unittest import mock

        from rocm10_samples_compat import pipeline
        from rocm10_samples_compat.redirects import DEFAULT_REDIRECTS
        from rocm10_samples_compat.rules import RULE_IDS

        cuda_root = mock.Mock()
        cuda_root.as_dict.return_value = {"version": 12090}
        with mock.patch.object(pipeline.environment, "evidence_environment", return_value={}), \
                mock.patch.object(pipeline, "environment_limitations", return_value=["x"]):
            evidence = _initial_evidence(
                _spec(),
                checkout=_checkout(Path("/c")),
                cuda_root=cuda_root,
                sample_temp=Path("/t"),
                arch="gfx1201",
                redirects=DEFAULT_REDIRECTS,
            )
        self.assertEqual(evidence["status"], "blocked")
        self.assertIsNone(evidence["blocked_at"])
        self.assertEqual(evidence["build"], {"c1": False})
        self.assertEqual(evidence["run"], {"c2": False})
        self.assertEqual(evidence["rules"], {"registry": list(RULE_IDS), "hits": {}})
        self.assertEqual(evidence["limitations"], ["x"])
        self.assertEqual(len(evidence["redirects"]["declared"]), len(DEFAULT_REDIRECTS))
        self.assertEqual(evidence["arch"], "gfx1201")


class BuildSourceTests(unittest.TestCase):
    def test_only_declared_executable_sources_are_selected(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            adapted = Path(root)
            (adapted / "demo.cu").write_text("", encoding="utf-8")
            (adapted / "demo_kernel.cu").write_text("", encoding="utf-8")
            spec = _spec(
                module_objects=(ModuleObject("demo_kernel.cu", "demo.fatbin"),)
            )
            self.assertEqual(_build_sources(adapted, spec), ["demo.cu"])

    def test_declared_source_must_exist(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            with self.assertRaises(StageError) as raised:
                _build_sources(Path(root), _spec())
            self.assertEqual(raised.exception.stage, "build")


class BuildCommandTests(unittest.TestCase):
    def test_default_build_targets_one_architecture_and_adds_no_flags(self) -> None:
        command = _command(_spec(), ("gfx1201", "gfx1036"))
        self.assertEqual(
            [item for item in command if item.startswith("--offload-arch=")],
            ["--offload-arch=gfx1201"],
        )
        self.assertNotIn("-fwrapv", command)

    def test_all_device_architectures_builds_a_fat_binary(self) -> None:
        command = _command(
            _spec(all_device_architectures=True), ("gfx1201", "gfx1036")
        )
        self.assertEqual(
            [item for item in command if item.startswith("--offload-arch=")],
            ["--offload-arch=gfx1201", "--offload-arch=gfx1036"],
        )

    def test_mpi_compiler_wrapper_is_selected(self) -> None:
        command = _command(_spec(compiler="mpicxx"))
        self.assertEqual(command[0], "mpicxx")
        self.assertIn("demo.cu", command)

    def test_wrapper_include_flags_reach_hipify_search_paths(self) -> None:
        arguments = [
            "-pthread",
            "-I",
            "/opt/mpi/include",
            "-isystem",
            "/opt/mpi/system",
            "-I/opt/mpi/include",
        ]
        self.assertEqual(
            _include_dirs_from_flags(arguments),
            (Path("/opt/mpi/include"), Path("/opt/mpi/system")),
        )

    def test_extra_flags_reach_the_hipcc_command_line(self) -> None:
        command = _command(_spec(extra_flags=("-fwrapv",)))
        self.assertIn("-fwrapv", command)
        # One argv token per flag: no entry may be split or reordered.
        self.assertEqual(command.count("-fwrapv"), 1)

    def test_extra_flags_precede_the_include_paths(self) -> None:
        command = _command(_spec(extra_flags=("-fwrapv",)))
        self.assertLess(command.index("-fwrapv"), command.index("-I"))


class DataDirTests(unittest.TestCase):
    def test_declared_data_dir_is_copied_into_the_run_directory(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            root_path = Path(root)
            sample = root_path / "sample"
            (sample / "data").mkdir(parents=True)
            (sample / "data" / "input.pgm").write_text("pixels", encoding="utf-8")
            run_dir = root_path / "run"
            run_dir.mkdir()

            _copy_data_dirs(_spec(("data",)), sample, run_dir)

            copied = run_dir / "data" / "input.pgm"
            self.assertTrue(copied.is_file())
            self.assertEqual(copied.read_text(encoding="utf-8"), "pixels")

    def test_missing_declared_data_dir_stops_the_run(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            root_path = Path(root)
            sample = root_path / "sample"
            sample.mkdir()
            run_dir = root_path / "run"
            run_dir.mkdir()

            with self.assertRaises(StageError) as raised:
                _copy_data_dirs(_spec(("data",)), sample, run_dir)
            self.assertEqual(raised.exception.stage, "run")

    def test_undeclared_data_dir_is_not_copied(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            root_path = Path(root)
            sample = root_path / "sample"
            (sample / "data").mkdir(parents=True)
            (sample / "data" / "input.pgm").write_text("pixels", encoding="utf-8")
            run_dir = root_path / "run"
            run_dir.mkdir()

            _copy_data_dirs(_spec(()), sample, run_dir)

            self.assertFalse((run_dir / "data").exists())

    def test_run_executes_inside_the_run_directory_with_the_data(self) -> None:
        # /bin/true exits 0 without reading stdin or needing a GPU, which is
        # all this test needs from the run stage.
        binary = Path("/bin/true")
        with tempfile.TemporaryDirectory() as root:
            root_path = Path(root)
            sample = root_path / "sample"
            (sample / "data").mkdir(parents=True)
            (sample / "data" / "input.pgm").write_text("pixels", encoding="utf-8")
            work = root_path / "work"
            work.mkdir()

            command, exit_code, _, log = _run(
                binary,
                spec=_spec(("data",)),
                sample_dir=sample,
                work=work,
                temp_root=root_path / ".tmp",
            )

            self.assertEqual(exit_code, 0)
            self.assertEqual(command, [str(binary)])
            self.assertTrue((work / "run" / "data" / "input.pgm").is_file())
            self.assertTrue(log.is_file())

    def test_run_launcher_precedes_the_binary(self) -> None:
        binary = Path("/bin/true")
        with tempfile.TemporaryDirectory() as root:
            root_path = Path(root)
            sample = root_path / "sample"
            sample.mkdir()
            work = root_path / "work"
            work.mkdir()

            command, exit_code, _, _ = _run(
                binary,
                spec=_spec(run_launcher=("/bin/echo",)),
                sample_dir=sample,
                work=work,
                temp_root=root_path / ".tmp",
            )

            self.assertEqual(exit_code, 0)
            self.assertEqual(command, ["/bin/echo", str(binary)])


class ModuleObjectTests(unittest.TestCase):
    """A built code object must reach the directory the binary runs in."""

    def test_built_code_object_is_copied_into_the_run_directory(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            root_path = Path(root)
            work = root_path / "work"
            (work / "modules").mkdir(parents=True)
            (work / "modules" / "kernel.fatbin").write_bytes(b"\x7fELF-device")
            run_dir = work / "run"
            run_dir.mkdir()
            spec = _spec(module_objects=(ModuleObject("kernel.cu", "kernel.fatbin"),))

            _copy_module_objects(spec, work, run_dir)

            copied = run_dir / "kernel.fatbin"
            self.assertTrue(copied.is_file())
            self.assertEqual(copied.read_bytes(), b"\x7fELF-device")

    def test_missing_code_object_stops_the_run(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            work = Path(root) / "work"
            work.mkdir()
            run_dir = work / "run"
            run_dir.mkdir()
            spec = _spec(module_objects=(ModuleObject("kernel.cu", "kernel.fatbin"),))

            with self.assertRaises(StageError) as raised:
                _copy_module_objects(spec, work, run_dir)
            self.assertEqual(raised.exception.stage, "run")

    def test_no_declared_code_object_copies_nothing(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            work = Path(root) / "work"
            work.mkdir()
            run_dir = work / "run"
            run_dir.mkdir()

            _copy_module_objects(_spec(), work, run_dir)

            self.assertEqual(list(run_dir.iterdir()), [])


if __name__ == "__main__":
    unittest.main()
