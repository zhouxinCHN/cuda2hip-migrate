"""Tests for the build/run/evidence helpers shared by the sample runner and verify."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from rocm10_samples_compat import stages
from rocm10_samples_compat.cuda_root import CudaRoot


class HipccCommandTests(unittest.TestCase):
    def test_layout_is_arch_flags_defines_includes_sources_output_libraries(self) -> None:
        command = stages.hipcc_command(
            compiler="hipcc",
            architectures=["gfx1201"],
            flags=["-fwrapv"],
            defines=["CUDART_VERSION=12090"],
            include_dirs=[Path("/a"), "/b"],
            sources=[Path("main.cu")],
            binary=Path("/out/bin"),
            libraries=["m"],
        )
        self.assertEqual(
            command,
            [
                "hipcc", "-O3", "-std=c++17", "--offload-arch=gfx1201", "-fwrapv",
                "-DCUDART_VERSION=12090", "-I", "/a", "-I", "/b", "main.cu",
                "-o", "/out/bin", "-lm",
            ],
        )

    def test_several_architectures_and_no_architecture(self) -> None:
        base = dict(
            compiler="mpicxx", flags=[], defines=[], include_dirs=[], sources=["a.cu"],
            binary=Path("b"), libraries=[],
        )
        multi = stages.hipcc_command(architectures=["gfx1201", "gfx1036"], **base)
        self.assertEqual(
            [item for item in multi if item.startswith("--offload-arch")],
            ["--offload-arch=gfx1201", "--offload-arch=gfx1036"],
        )
        self.assertEqual(multi[0], "mpicxx")
        none = stages.hipcc_command(architectures=[], **base)
        self.assertFalse(any(item.startswith("--offload-arch") for item in none))


class TrailingFlagsTests(unittest.TestCase):
    def test_trailing_flags_follow_defines_and_precede_includes(self) -> None:
        command = stages.hipcc_command(
            compiler="hipcc", architectures=["gfx1201"], flags=["-fgpu-rdc"],
            defines=["X=1"], trailing_flags=["-fopenmp"], include_dirs=["/i"],
            sources=["a.cu"], binary=Path("b"), libraries=[],
        )
        self.assertLess(command.index("-fgpu-rdc"), command.index("-DX=1"))
        self.assertLess(command.index("-DX=1"), command.index("-fopenmp"))
        self.assertLess(command.index("-fopenmp"), command.index("-I"))


class LimitationsTests(unittest.TestCase):
    def _root(self, version: int | None) -> CudaRoot:
        root = mock.Mock(spec=CudaRoot)
        root.version = version
        root.version_string = "12.0"
        return root

    def test_baseline_on_target_has_no_limitations(self) -> None:
        with mock.patch.object(stages.environment, "detected_rocm_version", return_value="10.0.0"):
            self.assertEqual(stages.environment_limitations(self._root(12090)), [])

    def test_reports_wrong_cuda_headers_and_wrong_rocm(self) -> None:
        with mock.patch.object(stages.environment, "detected_rocm_version", return_value="7.2.4"):
            result = stages.environment_limitations(self._root(12000))
        self.assertEqual(len(result), 2)
        self.assertIn("CUDA 12.0", result[0])
        self.assertIn("ROCm 7.2.4", result[1])


class EvidenceTests(unittest.TestCase):
    def test_json_is_sorted_with_trailing_newline(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = stages.write_evidence_json(Path(directory) / "e.json", {"b": 1, "a": 2})
            text = path.read_text(encoding="utf-8")
        self.assertTrue(text.endswith("\n"))
        self.assertEqual(json.loads(text), {"a": 2, "b": 1})
        self.assertLess(text.index('"a"'), text.index('"b"'))


if __name__ == "__main__":
    unittest.main()
