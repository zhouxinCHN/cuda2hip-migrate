"""Tests for the normalized case models and the CUDA Samples adapter."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from rocm10_samples_compat.case import (
    CASE_SCHEMA_VERSION,
    CHECK_EXIT_CODE,
    CHECK_STDOUT_CONTAINS,
    OVERALL_BLOCKED,
    OVERALL_FAILED,
    OVERALL_PASSED,
    SEMANTIC_FAILED,
    SEMANTIC_NOT_EVALUATED,
    SEMANTIC_NOT_RUN,
    SEMANTIC_PASSED,
    STAGE_FAILED,
    STAGE_NOT_RUN,
    STAGE_PASSED,
    STRENGTH_EXIT_STATUS_ONLY,
    STRENGTH_SAMPLE_SELF_CHECK,
)
from rocm10_samples_compat.pipeline import _write_sample_evidence
from rocm10_samples_compat.sample_case import (
    attach_case_evidence,
    case_result_from_sample,
    case_spec_from_sample,
)
from rocm10_samples_compat.spec import ModuleObject, SampleSpec


def _spec(mode: str = "marker", marker: str | None = "PASS") -> SampleSpec:
    return SampleSpec(
        name="demo",
        path="0_Introduction/demo",
        sources=("demo.cu", "kernel.cu"),
        libraries=("m",),
        run_args=("--iterations=2",),
        timeout_seconds=30,
        c3_mode=mode,
        c3_marker=marker,
        data_dirs=("data",),
        separable_compilation=True,
        module_objects=(ModuleObject("kernel.cu", "kernel.fatbin"),),
        extra_flags=("-fwrapv",),
        all_device_architectures=True,
        notes="adapter test",
    )


def _evidence(
    *,
    mode: str = "marker",
    conversion: str = "passed",
    c1: bool = True,
    c2: bool = True,
    exit_code: int = 0,
    marker_present: bool = True,
    blocked_at: str | None = None,
    include_exit_code: bool = True,
) -> dict[str, object]:
    c3_passed = c2 and (marker_present if mode == "marker" else True)
    run: dict[str, object] = {"c2": c2}
    if include_exit_code:
        run["exit_code"] = exit_code
    return {
        "conversion": {"status": conversion},
        "build": {"c1": c1},
        "run": run,
        "c3": {
            "mode": mode,
            "marker": "PASS" if mode == "marker" else None,
            "marker_present": marker_present,
            "passed": c3_passed,
        },
        "status": "blocked" if blocked_at else "rule-fixed",
        "blocked_at": blocked_at,
        "limitations": ["sample limitation"],
    }


class CaseSpecAdapterTests(unittest.TestCase):
    def test_marker_sample_maps_build_run_and_checks(self) -> None:
        case = case_spec_from_sample(_spec())

        self.assertEqual(case.case_id, "demo")
        self.assertEqual(case.origin, "sample")
        self.assertEqual(case.source_root, "0_Introduction/demo")
        self.assertEqual(case.build.sources, ("demo.cu", "kernel.cu"))
        self.assertEqual(case.build.libraries, ("m",))
        self.assertEqual(case.build.flags, ("-fwrapv",))
        self.assertTrue(case.build.separable_compilation)
        self.assertTrue(case.build.all_device_architectures)
        self.assertEqual(case.build.module_objects[0].output, "kernel.fatbin")
        self.assertEqual(case.run.args, ("--iterations=2",))
        self.assertEqual(case.run.timeout_seconds, 30)
        self.assertTrue(case.run.enabled)
        self.assertEqual(case.run.data_dirs, ("data",))
        self.assertEqual(
            [(check.kind, check.expected) for check in case.checks],
            [(CHECK_EXIT_CODE, 0), (CHECK_STDOUT_CONTAINS, "PASS")],
        )
        self.assertEqual(case.as_dict()["schema_version"], CASE_SCHEMA_VERSION)

    def test_exit_status_sample_declares_only_the_exit_check(self) -> None:
        case = case_spec_from_sample(_spec("exit-status", None))

        self.assertEqual(
            [(check.kind, check.expected) for check in case.checks],
            [(CHECK_EXIT_CODE, 0)],
        )


class CaseResultAdapterTests(unittest.TestCase):
    def test_marker_sample_passes_all_checks(self) -> None:
        result = case_result_from_sample(_spec(), _evidence())

        self.assertEqual(result.conversion_status, STAGE_PASSED)
        self.assertEqual(result.build_status, STAGE_PASSED)
        self.assertEqual(result.run_status, STAGE_PASSED)
        self.assertEqual([check.status for check in result.checks], ["passed", "passed"])
        self.assertEqual(result.semantic_status, SEMANTIC_PASSED)
        self.assertEqual(result.verification_strength, STRENGTH_SAMPLE_SELF_CHECK)
        self.assertEqual(result.overall_status, OVERALL_PASSED)
        self.assertEqual(result.limitations, ("sample limitation",))

    def test_exit_only_sample_is_not_reported_as_semantically_verified(self) -> None:
        result = case_result_from_sample(
            _spec("exit-status", None),
            _evidence(mode="exit-status"),
        )

        self.assertEqual(result.run_status, STAGE_PASSED)
        self.assertEqual(result.semantic_status, SEMANTIC_NOT_EVALUATED)
        self.assertEqual(result.verification_strength, STRENGTH_EXIT_STATUS_ONLY)
        self.assertEqual(result.overall_status, OVERALL_PASSED)

    def test_marker_not_found_fails_the_check_and_the_case(self) -> None:
        result = case_result_from_sample(
            _spec(),
            _evidence(marker_present=False, blocked_at="C3"),
        )

        self.assertEqual([check.status for check in result.checks], ["passed", "failed"])
        self.assertIsNone(result.checks[1].actual)
        self.assertEqual(result.semantic_status, SEMANTIC_FAILED)
        self.assertEqual(result.overall_status, OVERALL_FAILED)

    def test_hipify_block_keeps_later_stages_not_run(self) -> None:
        result = case_result_from_sample(
            _spec(),
            _evidence(
                conversion="failed",
                c1=False,
                c2=False,
                marker_present=False,
                blocked_at="hipify",
                include_exit_code=False,
            ),
        )

        self.assertEqual(result.conversion_status, STAGE_FAILED)
        self.assertEqual(result.build_status, STAGE_NOT_RUN)
        self.assertEqual(result.run_status, STAGE_NOT_RUN)
        self.assertEqual([check.status for check in result.checks], ["not-run", "not-run"])
        self.assertEqual(result.semantic_status, SEMANTIC_NOT_RUN)
        self.assertEqual(result.overall_status, OVERALL_BLOCKED)

    def test_build_failure_keeps_conversion_passed(self) -> None:
        result = case_result_from_sample(
            _spec(),
            _evidence(
                c1=False,
                c2=False,
                marker_present=False,
                blocked_at="C1",
                include_exit_code=False,
            ),
        )

        self.assertEqual(result.conversion_status, STAGE_PASSED)
        self.assertEqual(result.build_status, STAGE_FAILED)
        self.assertEqual(result.run_status, STAGE_NOT_RUN)
        self.assertEqual(result.semantic_status, SEMANTIC_NOT_RUN)
        self.assertEqual(result.overall_status, OVERALL_BLOCKED)

    def test_runtime_failure_after_a_successful_build_is_a_failed_case(self) -> None:
        result = case_result_from_sample(
            _spec(),
            _evidence(c2=False, exit_code=1, marker_present=False, blocked_at="C2"),
        )

        self.assertEqual(result.build_status, STAGE_PASSED)
        self.assertEqual(result.run_status, STAGE_FAILED)
        self.assertEqual(result.checks[0].status, STAGE_FAILED)
        self.assertEqual(result.semantic_status, SEMANTIC_FAILED)
        self.assertEqual(result.overall_status, OVERALL_FAILED)

    def test_attach_adds_case_and_result_without_removing_existing_fields(self) -> None:
        evidence = _evidence()
        result = attach_case_evidence(_spec(), evidence)

        self.assertEqual(result.overall_status, OVERALL_PASSED)
        self.assertEqual(evidence["case"]["case_id"], "demo")  # type: ignore[index]
        self.assertEqual(
            evidence["result"]["overall_status"],  # type: ignore[index]
            OVERALL_PASSED,
        )
        self.assertEqual(evidence["c3"]["passed"], True)  # type: ignore[index]

    def test_pipeline_serializes_the_normalized_case_and_result(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            work = Path(directory)
            _write_sample_evidence(work, _spec(), _evidence())

            written = json.loads((work / "evidence.json").read_text(encoding="utf-8"))

        self.assertEqual(written["case"]["case_id"], "demo")
        self.assertEqual(written["result"]["overall_status"], OVERALL_PASSED)
        self.assertEqual(written["result"]["build_status"], STAGE_PASSED)
        self.assertTrue(written["build"]["c1"])
        self.assertTrue(written["c3"]["passed"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
