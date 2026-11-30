"""Tests for adapting a standalone .cu file without a case descriptor."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from rocm10_samples_compat.case import (
    CASE_ORIGIN_SOURCE,
    CHECK_EXIT_CODE,
    CHECK_STDOUT_CONTAINS,
)
from rocm10_samples_compat.source_case import SourceCaseError, case_spec_from_source


class SourceCaseAdapterTests(unittest.TestCase):
    def test_single_cu_file_needs_no_sidecar_or_build_system(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "standalone.cu"
            source.write_text("int main() { return 0; }\n", encoding="utf-8")

            case = case_spec_from_source(source)

        self.assertEqual(case.case_id, "standalone")
        self.assertEqual(case.origin, CASE_ORIGIN_SOURCE)
        self.assertEqual(case.source_root, str(root.resolve()))
        self.assertEqual(case.build.sources, ("standalone.cu",))
        self.assertEqual(case.build.include_dirs, ())
        self.assertEqual(case.build.libraries, ())
        self.assertEqual(case.build.flags, ())
        self.assertTrue(case.run.enabled)
        self.assertEqual(case.run.timeout_seconds, 300)
        self.assertEqual(
            [(check.kind, check.expected) for check in case.checks],
            [(CHECK_EXIT_CODE, 0)],
        )
        self.assertIn("no case descriptor", case.notes)
        self.assertTrue(case.as_dict()["run"]["enabled"])  # type: ignore[index]

    def test_explicit_options_map_to_the_case(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            include = root / "include"
            include.mkdir()
            source = root / "input.cu"
            source.write_text("int main() { return 2; }\n", encoding="utf-8")

            case = case_spec_from_source(
                source,
                case_id="api-example",
                include_dirs=(include,),
                defines=("FEATURE=1",),
                libraries=("hipblas",),
                flags=("-std=c++17", "-O2"),
                run_args=("--message=hello world",),
                timeout_seconds=17,
                expected_exit_code=2,
                expected_stdout=("Test PASSED",),
            )

        self.assertEqual(case.case_id, "api-example")
        self.assertEqual(case.build.include_dirs, (str(include.resolve()),))
        self.assertEqual(case.build.defines, ("FEATURE=1",))
        self.assertEqual(case.build.libraries, ("hipblas",))
        self.assertEqual(case.build.flags, ("-std=c++17", "-O2"))
        self.assertEqual(case.run.args, ("--message=hello world",))
        self.assertEqual(case.run.timeout_seconds, 17)
        self.assertEqual(
            [(check.kind, check.expected) for check in case.checks],
            [(CHECK_EXIT_CODE, 2), (CHECK_STDOUT_CONTAINS, "Test PASSED")],
        )

    def test_compile_only_disables_the_run_and_its_checks(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "kernel.cu"
            source.write_text("__global__ void kernel() {}\n", encoding="utf-8")

            case = case_spec_from_source(source, compile_only=True)

        self.assertFalse(case.run.enabled)
        self.assertEqual(case.run.args, ())
        self.assertEqual(case.checks, ())

    def test_rejects_non_cu_and_directory_inputs(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            text_source = root / "input.cpp"
            text_source.write_text("int main() { return 0; }\n", encoding="utf-8")

            with self.assertRaisesRegex(SourceCaseError, "must have a .cu suffix"):
                case_spec_from_source(text_source)
            with self.assertRaisesRegex(SourceCaseError, "not a directory"):
                case_spec_from_source(root)
            with self.assertRaisesRegex(SourceCaseError, "does not exist"):
                case_spec_from_source(root / "missing.cu")

    def test_rejects_invalid_case_id_and_build_tokens(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "input.cu"
            source.write_text("int main() { return 0; }\n", encoding="utf-8")

            with self.assertRaisesRegex(SourceCaseError, "path-free"):
                case_spec_from_source(source, case_id="../escape")
            with self.assertRaisesRegex(SourceCaseError, "starting with '-'"):
                case_spec_from_source(source, flags=("std=c++17",))
            with self.assertRaisesRegex(SourceCaseError, "one flag"):
                case_spec_from_source(source, flags=("-std=c++17 -O2",))

    def test_rejects_invalid_timeout_and_compile_only_checks(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "input.cu"
            source.write_text("int main() { return 0; }\n", encoding="utf-8")

            with self.assertRaisesRegex(SourceCaseError, "must be positive"):
                case_spec_from_source(source, timeout_seconds=0)
            with self.assertRaisesRegex(SourceCaseError, "must be an integer"):
                case_spec_from_source(source, timeout_seconds=True)  # type: ignore[arg-type]
            with self.assertRaisesRegex(SourceCaseError, "must not be negative"):
                case_spec_from_source(source, expected_exit_code=-1)
            with self.assertRaisesRegex(SourceCaseError, "compile-only"):
                case_spec_from_source(
                    source,
                    compile_only=True,
                    expected_stdout=("PASS",),
                )

    def test_rejects_a_missing_include_directory(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "input.cu"
            source.write_text("int main() { return 0; }\n", encoding="utf-8")

            with self.assertRaisesRegex(SourceCaseError, "include directory does not exist"):
                case_spec_from_source(source, include_dirs=(Path(directory) / "nope",))


if __name__ == "__main__":
    unittest.main(verbosity=2)
