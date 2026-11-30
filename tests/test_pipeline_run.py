"""Tests for how a spec's declared data directories reach the run directory.

Samples such as ``simpleTexture`` read input files relative to the working
directory. The pipeline runs every binary from ``<artifacts>/<sample>/run``, so
the data tree has to be copied there, and a declared-but-missing directory must
fail instead of being skipped.
"""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

from rocm10_samples_compat.pipeline import (
    StageError,
    _copy_data_dirs,
    _copy_module_objects,
    _run,
)
from rocm10_samples_compat.spec import ModuleObject, SampleSpec


def _spec(
    data_dirs: tuple[str, ...] = (),
    module_objects: tuple[ModuleObject, ...] = (),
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
        notes="",
    )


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
        # /bin/cat prints nothing and exits 0 without needing a GPU, which is
        # all this test needs from the run stage.
        binary = Path(sys.executable)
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
