"""Tests for the shared conversion core without a project or sample layer."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from rocm10_samples_compat.conversion import (
    ConversionRequest,
    ConversionState,
    TranslationUnit,
    packaged_overlay,
    run_conversion,
)
from rocm10_samples_compat.cuda_root import CudaRoot
from rocm10_samples_compat.hipify import HipifyError, HipifyResult
from rocm10_samples_compat.process import ToolResult
from rocm10_samples_compat.redirects import DEFAULT_REDIRECTS


def _write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def _fake_hipify(source: Path, output: Path, **kwargs: object) -> HipifyResult:
    output.parent.mkdir(parents=True, exist_ok=True)
    text = source.read_text(encoding="utf-8").replace(
        "#include <cuda_runtime.h>", "#include <hip/hip_runtime.h>"
    )
    output.write_text(text, encoding="utf-8")
    return HipifyResult(
        source=source,
        output=output,
        result=ToolResult(
            command=("hipify-clang", str(source)),
            returncode=0,
            stdout="",
            stderr="",
        ),
    )


class RunConversionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.input = self.root / "input"
        self.preprocessed = self.root / "preprocessed"
        self.hipified = self.root / "hipified"
        self.adapted = self.root / "adapted"
        _write(
            self.preprocessed / "main.cu",
            "#include <helper_cuda.h>\n"
            "#include <cuda_runtime.h>\n"
            "__global__ void k(unsigned *p) { unsigned l; asm(\"mov.u32 %0, %%laneid;\" : \"=r\"(l)); *p = l; }\n",
        )
        _write(self.preprocessed / "data.bin", "payload\n")
        _write(self.input / "main.cu", "original\n")
        self.cuda_root = CudaRoot(
            path=self.root / "cuda",
            version=12090,
            version_string="12.9",
            synthetic=False,
            detection="test",
        )

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def _request(self, *, compile_database: bool = False) -> ConversionRequest:
        return ConversionRequest(
            input_root=self.input,
            preprocessed=self.preprocessed,
            hipified=self.hipified,
            adapted=self.adapted,
            overlay=packaged_overlay(),
            cuda_root=self.cuda_root,
            units=(TranslationUnit(Path("main.cu")),),
            temp_dir=self.root / "tmp",
            compile_database=compile_database,
            hipify=_fake_hipify,
        )

    def test_routes_hipifies_and_applies_rules_without_a_project_layer(self) -> None:
        state = ConversionState(copied_files=["main.cu", "data.bin"])

        result = run_conversion(self._request(), state=state)

        self.assertEqual([item.header for item in result.redirects], ["helper_cuda.h"])
        self.assertIn("rocm10_compat/helper_cuda.h", (self.preprocessed / "main.cu").read_text())
        adapted = (self.adapted / "main.cu").read_text(encoding="utf-8")
        self.assertIn("#include <hip/hip_runtime.h>", adapted)
        self.assertIn("l = __lane_id();", adapted)
        self.assertNotIn("asm(", adapted)
        self.assertTrue((self.adapted / "data.bin").is_file())
        self.assertIn("common-helpers", result.requirements["features"])  # type: ignore[index]
        self.assertEqual(result.state.translated_units, 1)
        self.assertFalse(any(issue.blocking for issue in result.state.issues))

    def test_compile_database_selection_warns_about_an_untranslated_source(self) -> None:
        _write(self.preprocessed / "other.cu", "__global__ void other() {}\n")
        state = ConversionState(copied_files=["main.cu", "other.cu"])

        result = run_conversion(self._request(compile_database=True), state=state)

        kinds = [issue.kind for issue in result.state.issues]
        self.assertIn("source-not-in-compile-database", kinds)

    def test_a_core_run_does_not_require_cmake_or_a_sample_checkout(self) -> None:
        result = run_conversion(self._request(), state=ConversionState(copied_files=["main.cu"]))

        self.assertTrue(result.requirements["features"])
        self.assertFalse((self.root / "CMakeLists.txt").exists())


class FlatSampleModeTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.input = self.root / "sample"
        self.preprocessed = self.root / "preprocessed"
        self.hipified = self.root / "hipified"
        self.adapted = self.root / "adapted"
        self.common = self.root / "common"
        _write(self.input / "main.cu", "original\n")
        _write(
            self.preprocessed / "main.cu",
            "#include <helper_cuda.h>\n"
            "#include <cuda_runtime.h>\n"
            "int main() { return 0; }\n",
        )
        self.cuda_root = CudaRoot(
            path=self.root / "cuda",
            version=12090,
            version_string="12.9",
            synthetic=False,
            detection="test",
        )

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def _request(self, hipify: object, *, stop: bool = True) -> ConversionRequest:
        return ConversionRequest(
            input_root=self.input,
            preprocessed=self.preprocessed,
            hipified=self.hipified,
            adapted=self.adapted,
            overlay=packaged_overlay(),
            cuda_root=self.cuda_root,
            units=(TranslationUnit(Path("main.cu")),),
            temp_dir=self.root / "tmp",
            hipify=hipify,  # type: ignore[arg-type]
            redirects=DEFAULT_REDIRECTS,
            require_remaining_redirects=True,
            recursive=False,
            extra_defines=("CUDART_VERSION=12090",),
            include_dirs=(self.common, packaged_overlay()),
            clang_args=("-include", "parse_support.h", "-fgpu-rdc"),
            standalone_headers=False,
            cuda_version_define=False,
            inspect_residuals=False,
            stop_on_hipify_error=stop,
        )

    def test_flat_mode_supplies_global_options_and_explicit_redirects(self) -> None:
        captured: dict[str, object] = {}

        def fake(source: Path, output: Path, **kwargs: object) -> HipifyResult:
            captured.update(kwargs)
            return _fake_hipify(source, output)

        result = run_conversion(self._request(fake))

        extra_args = captured["extra_args"]
        self.assertIn("-DCUDART_VERSION=12090", extra_args)  # type: ignore[operator]
        self.assertEqual(extra_args.count("-DCUDART_VERSION=12090"), 1)  # type: ignore[union-attr]
        self.assertEqual(
            captured["clang_args"], ("-include", "parse_support.h", "-fgpu-rdc")
        )
        self.assertEqual(result.redirects, DEFAULT_REDIRECTS)
        self.assertFalse((self.adapted / "nested").exists())
        self.assertEqual(result.state.translated_units, 1)

    def test_hipify_failure_can_stop_before_the_rule_stage(self) -> None:
        def failing(source: Path, output: Path, **kwargs: object) -> HipifyResult:
            raise HipifyError("translation failed")

        with self.assertRaisesRegex(HipifyError, "translation failed"):
            run_conversion(self._request(failing))

    def test_hipify_failure_is_recorded_when_the_caller_wants_to_continue(self) -> None:
        def failing(source: Path, output: Path, **kwargs: object) -> HipifyResult:
            raise HipifyError("translation failed")

        result = run_conversion(self._request(failing, stop=False))

        self.assertTrue(any(issue.kind == "hipify-failure" for issue in result.state.issues))
        self.assertTrue((self.adapted / "main.cu").is_file())


if __name__ == "__main__":
    unittest.main(verbosity=2)
