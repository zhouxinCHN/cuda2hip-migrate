"""Optional end-to-end test for ``verify`` on a ROCm host.

Skipped on machines without hipify-clang/hipcc or a gfx device. On the Docker
target it converts, builds and runs one standalone CUDA source.
"""

from __future__ import annotations

import shutil
import tempfile
import unittest
from pathlib import Path

from rocm10_samples_compat.case import OVERALL_PASSED, STRENGTH_VERIFIED
from rocm10_samples_compat.environment import primary_gfx_architecture
from rocm10_samples_compat.source_case import case_spec_from_source
from rocm10_samples_compat.verify import verify_source_case

SOURCE = """\
#include <cstdio>
#include <cuda_runtime.h>

__global__ void twice(int *value) {
  *value *= 2;
}

int main() {
  int host = 21;
  int *device = nullptr;
  cudaMalloc(&device, sizeof(int));
  cudaMemcpy(device, &host, sizeof(int), cudaMemcpyHostToDevice);
  twice<<<1, 1>>>(device);
  cudaMemcpy(&host, device, sizeof(int), cudaMemcpyDeviceToHost);
  cudaFree(device);
  printf("VERIFY %s\\n", host == 42 ? "PASS" : "FAIL");
  return host == 42 ? 0 : 1;
}
"""


class VerifyIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if shutil.which("hipify-clang") is None or shutil.which("hipcc") is None:
            raise unittest.SkipTest("hipify-clang or hipcc is not installed")
        if primary_gfx_architecture() is None:
            raise unittest.SkipTest("rocminfo reported no GPU architecture")

    def test_standalone_source_is_converted_built_run_and_checked(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "input" / "standalone.cu"
            source.parent.mkdir()
            source.write_text(SOURCE, encoding="utf-8")
            case = case_spec_from_source(
                source,
                expected_stdout=("VERIFY PASS",),
            )

            run = verify_source_case(case, output_root=root / "output")

            self.assertEqual(run.status, OVERALL_PASSED, run.evidence)
            result = run.evidence["result"]
            self.assertEqual(result["overall_status"], OVERALL_PASSED)  # type: ignore[index]
            self.assertEqual(
                result["verification_strength"],  # type: ignore[index]
                STRENGTH_VERIFIED,
            )
            self.assertTrue(run.evidence_path.is_file())


if __name__ == "__main__":
    unittest.main(verbosity=2)
