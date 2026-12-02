"""Tests for sample specs and the packaged overlay contract."""

from __future__ import annotations

import re
import unittest
from pathlib import Path

from rocm10_samples_compat.pipeline import overlay_directory
from rocm10_samples_compat.spec import ADAPTATION_DEFINES, SpecError, load_spec, spec_names

PACKAGE_ROOT = Path(__file__).resolve().parents[1] / "src" / "rocm10_samples_compat"
OVERLAY_HEADER = PACKAGE_ROOT / "overlay" / "rocm10_compat" / "helper_cuda.h"
DRIVER_OVERLAY_HEADER = (
    PACKAGE_ROOT / "overlay" / "rocm10_compat" / "helper_cuda_drvapi.h"
)


RETAINED_SPECS = {
    "alignedTypes",
    "BlackScholes",
    "clock",
    "cudaOpenMP",
    "deviceQuery",
    "fp16ScalarProduct",
    "inlinePTX",
    "quasirandomGenerator",
    "scalarProd",
    "simpleAtomicIntrinsics",
    "simpleMPI",
    "simpleMultiCopy",
    "simpleOccupancy",
    "simplePrintf",
    "simpleStreams",
    "simpleTemplates",
    "simpleTexture",
    "simpleZeroCopy",
    "StreamPriorities",
    "template",
    "topologyQuery",
    "vectorAdd",
}


class SpecTests(unittest.TestCase):
    def test_every_packaged_spec_loads(self) -> None:
        self.assertTrue(spec_names())
        for name in spec_names():
            spec = load_spec(name)
            self.assertEqual(spec.name, name)
            self.assertIn(spec.c3_mode, ("marker", "exit-status"))

    def test_p0_samples_have_specs(self) -> None:
        expected = {
            "deviceQuery",
            "vectorAdd",
            "simpleStreams",
            "scalarProd",
        }
        self.assertTrue(expected.issubset(set(spec_names())))

    def test_packaged_specs_are_exactly_the_retained_set(self) -> None:
        # Samples that need an adaptation not yet implemented have no spec;
        # see skills/cuda-samples-v12.9-rocm10/references/known-issues.md.
        self.assertEqual(set(spec_names()), RETAINED_SPECS)

    def test_unknown_spec_is_reported(self) -> None:
        with self.assertRaises(SpecError):
            load_spec("doesNotExist")

    def test_data_dirs_must_stay_inside_the_sample(self) -> None:
        from rocm10_samples_compat.spec import _validate

        base = {
            "schema_version": 1,
            "name": "demo",
            "path": "0_Introduction/demo",
            "sources": ["demo.cu"],
            "run": {"data_dirs": ["data"]},
            "c3": {"mode": "exit-status"},
        }
        self.assertEqual(_validate("demo", base).data_dirs, ("data",))

        for bad in ("/etc", "../outside", "data/../.."):
            with self.subTest(bad=bad):
                payload = {
                    **base,
                    "run": {"data_dirs": [bad]},
                }
                with self.assertRaises(SpecError):
                    _validate("demo", payload)

    def test_separable_compilation_must_be_boolean(self) -> None:
        from rocm10_samples_compat.spec import _validate

        base = {
            "schema_version": 1,
            "name": "demo",
            "path": "0_Introduction/demo",
            "sources": ["demo.cu"],
            "c3": {"mode": "exit-status"},
        }
        self.assertFalse(_validate("demo", base).separable_compilation)
        self.assertTrue(
            _validate("demo", {**base, "build": {"separable_compilation": True}}).separable_compilation
        )
        with self.assertRaises(SpecError):
            _validate("demo", {**base, "build": {"separable_compilation": "yes"}})

    def test_module_objects_are_validated(self) -> None:
        from rocm10_samples_compat.spec import _validate

        base = {
            "schema_version": 1,
            "name": "demo",
            "path": "0_Introduction/demo",
            "sources": ["demo.cu"],
            "c3": {"mode": "exit-status"},
        }
        ok = _validate(
            "demo",
            {
                **base,
                "build": {
                    "module_objects": [{"source": "k.cu", "output": "k.fatbin"}]
                },
            },
        )
        self.assertEqual(len(ok.module_objects), 1)
        self.assertEqual(ok.module_objects[0].source, "k.cu")
        self.assertEqual(ok.module_objects[0].output, "k.fatbin")
        self.assertEqual(_validate("demo", base).module_objects, ())

        bad_builds = (
            {"module_objects": "k.cu"},
            {"module_objects": ["k.cu"]},
            {"module_objects": [{"output": "k.fatbin"}]},
            {"module_objects": [{"source": "k.cu"}]},
            {"module_objects": [{"source": "k.cu", "output": "/tmp/k.fatbin"}]},
            {"module_objects": [{"source": "../k.cu", "output": "k.fatbin"}]},
        )
        for build in bad_builds:
            with self.subTest(build=build):
                with self.assertRaises(SpecError):
                    _validate("demo", {**base, "build": build})

    def test_module_objects_declare_a_code_object(self) -> None:
        from rocm10_samples_compat.spec import _validate

        spec = _validate(
            "vectorAddDrv",
            {
                "schema_version": 1,
                "name": "vectorAddDrv",
                "path": "0_Introduction/vectorAddDrv",
                "sources": ["vectorAddDrv.cpp"],
                "c3": {"mode": "exit-status"},
                "build": {
                    "module_objects": [
                        {"source": "vectorAdd_kernel.cu", "output": "vectorAdd_kernel64.fatbin"}
                    ]
                },
            },
        )
        self.assertEqual(len(spec.module_objects), 1)
        obj = spec.module_objects[0]
        self.assertEqual(obj.source, "vectorAdd_kernel.cu")
        self.assertEqual(obj.output, "vectorAdd_kernel64.fatbin")
        self.assertNotIn(obj.source, spec.sources)

    def test_extra_flags_must_be_single_flags(self) -> None:
        from rocm10_samples_compat.spec import _validate

        base = {
            "schema_version": 1,
            "name": "demo",
            "path": "0_Introduction/demo",
            "sources": ["demo.cu"],
            "c3": {"mode": "exit-status"},
        }
        ok = _validate("demo", {**base, "build": {"extra_flags": ["-fwrapv"]}})
        self.assertEqual(ok.extra_flags, ("-fwrapv",))
        self.assertEqual(_validate("demo", base).extra_flags, ())

        bad_builds = (
            {"extra_flags": "-fwrapv"},
            {"extra_flags": ["fwrapv"]},
            {"extra_flags": ["-DNAME=two words"]},
            {"extra_flags": [""]},
            {"extra_flags": [1]},
        )
        for build in bad_builds:
            with self.subTest(build=build):
                with self.assertRaises(SpecError):
                    _validate("demo", {**base, "build": build})

    def test_all_device_architectures_must_be_boolean(self) -> None:
        from rocm10_samples_compat.spec import _validate

        base = {
            "schema_version": 1,
            "name": "demo",
            "path": "0_Introduction/demo",
            "sources": ["demo.cu"],
            "c3": {"mode": "exit-status"},
        }
        self.assertFalse(_validate("demo", base).all_device_architectures)
        self.assertTrue(
            _validate(
                "demo", {**base, "build": {"all_device_architectures": True}}
            ).all_device_architectures
        )
        with self.assertRaises(SpecError):
            _validate("demo", {**base, "build": {"all_device_architectures": "all"}})

    def test_p2_build_capabilities_are_declared_where_measured(self) -> None:
        self.assertIn("-fwrapv", load_spec("simpleOccupancy").extra_flags)
        self.assertIn("-fopenmp", load_spec("cudaOpenMP").extra_flags)
        # Every other packaged spec keeps the default build: both capabilities
        # are opt-in and their reason is recorded per sample.
        with_flags = {"simpleOccupancy", "cudaOpenMP"}
        for name in spec_names():
            if name in with_flags:
                continue
            self.assertEqual(load_spec(name).extra_flags, (), name)
        multi_device = {"cudaOpenMP"}
        for name in multi_device:
            self.assertTrue(load_spec(name).all_device_architectures, name)
        for name in spec_names():
            if name in multi_device:
                continue
            self.assertFalse(load_spec(name).all_device_architectures, name)

    def test_mpi_spec_declares_generic_build_and_run_launchers(self) -> None:
        from rocm10_samples_compat.spec import _validate

        base = {
            "schema_version": 1,
            "name": "demo",
            "path": "0_Introduction/demo",
            "sources": ["demo.cu"],
            "c3": {"mode": "exit-status"},
        }
        default = _validate("demo", base)
        self.assertEqual(default.compiler, "hipcc")
        self.assertEqual(default.run_launcher, ())

        mpi = load_spec("simpleMPI")
        self.assertEqual(mpi.compiler, "mpicxx")
        self.assertEqual(mpi.run_launcher, ("mpirun", "-np", "2"))
        self.assertEqual(mpi.c3_marker, "PASSED")

        invalid = (
            {"build": {"compiler": "gcc"}},
            {"run": {"launcher": "mpirun"}},
            {"run": {"launcher": [""]}},
        )
        for change in invalid:
            with self.subTest(change=change):
                with self.assertRaises(SpecError):
                    _validate("demo", {**base, **change})

    def test_adaptation_define_pins_cuda_baseline(self) -> None:
        self.assertIn("CUDART_VERSION=12090", ADAPTATION_DEFINES)


class OverlayContractTests(unittest.TestCase):
    """The parse branch and the build branch must declare the same surface.

    This pins names, arity and the parameters that are intentionally different.
    It does not prove the two branches behave identically: the parse branch has
    no bodies at all, and the collector types differ by design (the CUDA-side
    call sites pass ``cudaError_t``, an unscoped enum, where the build branch
    takes ``hipError_t``).
    """

    #: Function name -> parameter count, for both branches.
    EXPECTED_ARITY = {
        "check": 4,
        "getLastError": 0,
        "getLastCudaError": 1,
        "_ConvertSMVer2Cores": 2,
        "_ConvertSMVer2ArchName": 2,
        "gpuDeviceInit": 1,
        "gpuGetMaxGflopsDeviceId": 0,
        "findCudaDevice": 2,
        "checkCudaCapabilities": 2,
    }

    SIGNATURE = re.compile(r"inline\s+(?P<head>[^;{()]*?)\((?P<params>[^;{]*?)\)", re.S)

    @classmethod
    def setUpClass(cls) -> None:
        cls.text = OVERLAY_HEADER.read_text(encoding="utf-8")
        cls.parse_branch = cls.text.split("#else  // hipify-clang parse")[1].split(
            "#endif  // __HIPCC__"
        )[0]
        cls.build_branch = cls.text.split("#if defined(__HIPCC__)", 2)[-1]

    @classmethod
    def _signatures(cls, fragment: str) -> dict[str, tuple[str, list[str]]]:
        signatures: dict[str, tuple[str, list[str]]] = {}
        for match in cls.SIGNATURE.finditer(fragment):
            head = " ".join(match.group("head").split())
            identifiers = re.findall(r"[A-Za-z_]\w*", head)
            if not identifiers:
                continue
            name = identifiers[-1]
            if name not in cls.EXPECTED_ARITY:
                continue
            return_type = head[: head.rfind(name)].strip()
            params = " ".join(match.group("params").split())
            parameters = [] if not params else [item.strip() for item in params.split(",")]
            signatures[name] = (return_type, parameters)
        return signatures

    def test_both_branches_declare_the_same_names(self) -> None:
        self.assertEqual(
            set(self._signatures(self.parse_branch)),
            set(self._signatures(self.build_branch)),
        )

    def test_arity_is_pinned_for_every_helper(self) -> None:
        for branch in (self.parse_branch, self.build_branch):
            arity = {
                name: len(params)
                for name, (_ret, params) in self._signatures(branch).items()
            }
            self.assertEqual(arity, self.EXPECTED_ARITY)

    def test_check_is_generic_in_both_branches(self) -> None:
        """check() must accept library status codes, not only runtime errors.

        Upstream helper_cuda.h makes it a template; a hipError_t-only parameter
        rejects the cufftResult/hipfftResult a math-library sample passes.
        """
        parse_params = self._signatures(self.parse_branch)["check"][1]
        build_params = self._signatures(self.build_branch)["check"][1]
        self.assertTrue(parse_params[0].startswith("T result"))
        self.assertTrue(build_params[0].startswith("T result"))
        self.assertIn("template <typename T>", self.parse_branch)
        self.assertIn("template <typename T>", self.build_branch)

    def test_hipfft_error_names_are_covered(self) -> None:
        """The capacity the first math-library sample needs must be present."""
        self.assertIn("#ifdef HIPFFT_H_", self.build_branch)
        self.assertIn("rocm10GetErrorName(hipfftResult error)", self.build_branch)
        self.assertIn("HIPFFT_SUCCESS", self.build_branch)

    def test_blas_sparse_and_rand_error_names_are_covered(self) -> None:
        self.assertIn("#ifdef HIPBLAS_H", self.build_branch)
        self.assertIn("hipblasStatusToString(error)", self.build_branch)
        self.assertIn("#ifdef HIPSPARSE_H", self.build_branch)
        self.assertIn("hipsparseGetErrorName(error)", self.build_branch)
        self.assertIn("#ifdef HIPRAND_H_", self.build_branch)
        self.assertIn("rocm10GetErrorName(hiprandStatus_t error)", self.build_branch)
        self.assertIn("HIPRAND_STATUS_ARCH_MISMATCH", self.build_branch)

    def test_parse_branch_has_no_bodies(self) -> None:
        """A body in the parse branch would be compiled only by hipify-clang."""
        self.assertNotIn("{", self.parse_branch.split("inline")[-1])

    def test_hipcc_branch_is_guarded(self) -> None:
        self.assertTrue(self.text.count("#if defined(__HIPCC__)") >= 1)
        self.assertIn("checkCudaErrors", self.text)

    def test_host_only_transitive_include_is_mirrored(self) -> None:
        """The real helper_cuda.h includes <helper_string.h>; both branches must.

        NV12toBGRandResize includes only helper_cuda.h and then calls
        checkCmdLineFlag(), so dropping this include removes declarations the
        sample uses.
        """
        include_branch = self.text.split("#if defined(__HIPCC__)", 1)[1].split(
            "#else  // hipify-clang parse"
        )[0]
        self.assertEqual(self.text.count("#include <helper_string.h>"), 2)
        self.assertIn("#include <helper_string.h>", include_branch)
        self.assertIn("#include <helper_string.h>", self.parse_branch)

    def test_overlay_directory_contains_the_header(self) -> None:
        header = overlay_directory() / "rocm10_compat" / "helper_cuda.h"
        self.assertTrue(header.is_file())


class DriverOverlayContractTests(OverlayContractTests):
    """Same contract for the driver-API helper, measured against two samples.

    deviceQueryDrv is the first sample that reads device attributes through
    ``getCudaAttribute`` and computes SM cores through
    ``_ConvertSMVer2CoresDRV``; both names have to exist in the parse branch or
    hipify-clang stops with "use of undeclared identifier" before the build
    ever runs.
    """

    EXPECTED_ARITY = {
        "rocm10DrvCheckCudaErrors": 3,
        "getCudaAttribute": 3,
        "_ConvertSMVer2CoresDRV": 2,
        "gpuDeviceInitDRV": 2,
        "gpuGetMaxGflopsDeviceIdDRV": 0,
        "findCudaDeviceDRV": 2,
        "findFatbinPath": 4,
    }

    @classmethod
    def setUpClass(cls) -> None:
        cls.text = DRIVER_OVERLAY_HEADER.read_text(encoding="utf-8")
        cls.parse_branch = cls.text.split("#else  // hipify-clang parse")[1].split(
            "#endif  // __HIPCC__"
        )[0]
        cls.build_branch = cls.text.split("#if defined(__HIPCC__)", 2)[-1]

    def test_hipfft_error_names_are_covered(self) -> None:
        self.skipTest("hipFFT error names belong to the runtime helper header")

    def test_blas_sparse_and_rand_error_names_are_covered(self) -> None:
        self.skipTest("math-library error names belong to the runtime helper header")

    def test_check_is_generic_in_both_branches(self) -> None:
        self.skipTest("the driver helper has no check() wrapper")

    def test_host_only_transitive_include_is_mirrored(self) -> None:
        self.skipTest("the driver helper includes helper_string.h once, outside branches")

    def test_overlay_directory_contains_the_header(self) -> None:
        self.assertTrue(DRIVER_OVERLAY_HEADER.is_file())


if __name__ == "__main__":
    unittest.main()
