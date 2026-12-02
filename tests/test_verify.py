"""Tests for standalone source verification without ROCm tools."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from rocm10_samples_compat.case import (
    CHECK_EXIT_CODE,
    CHECK_STDOUT_CONTAINS,
    OVERALL_BLOCKED,
    OVERALL_FAILED,
    OVERALL_PASSED,
    SEMANTIC_NOT_EVALUATED,
    SEMANTIC_PASSED,
    STAGE_FAILED,
    STAGE_NOT_RUN,
    STAGE_PASSED,
    STRENGTH_BUILD_ONLY,
    STRENGTH_EXIT_STATUS_ONLY,
    STRENGTH_VERIFIED,
    CaseSpec,
)
from rocm10_samples_compat.source_case import case_spec_from_source
from rocm10_samples_compat.verify import _build_command, _case_result


def _case(
    *,
    expected_stdout: tuple[str, ...] = (),
    compile_only: bool = False,
) -> tuple[CaseSpec, tempfile.TemporaryDirectory[str]]:
    temporary = tempfile.TemporaryDirectory()
    root = Path(temporary.name)
    source = root / "input.cu"
    source.write_text("int main() { return 0; }\n", encoding="utf-8")
    case = case_spec_from_source(
        source,
        expected_stdout=expected_stdout,
        compile_only=compile_only,
    )
    return case, temporary


class CaseResultTests(unittest.TestCase):
    def test_exit_only_success_is_passed_but_not_semantically_evaluated(self) -> None:
        case, temporary = _case()
        with temporary:
            result = _case_result(
                case,
                conversion_status=STAGE_PASSED,
                build_status=STAGE_PASSED,
                run_status=STAGE_PASSED,
                exit_code=0,
                stdout="",
                limitations=(),
            )
        self.assertEqual(result.overall_status, OVERALL_PASSED)
        self.assertEqual(result.semantic_status, SEMANTIC_NOT_EVALUATED)
        self.assertEqual(result.verification_strength, STRENGTH_EXIT_STATUS_ONLY)
        self.assertEqual(result.checks[0].kind, CHECK_EXIT_CODE)
        self.assertTrue(result.checks[0].passed)

    def test_stdout_check_makes_the_case_verified(self) -> None:
        case, temporary = _case(expected_stdout=("VERIFY PASS",))
        with temporary:
            result = _case_result(
                case,
                conversion_status=STAGE_PASSED,
                build_status=STAGE_PASSED,
                run_status=STAGE_PASSED,
                exit_code=0,
                stdout="VERIFY PASS\n",
                limitations=(),
            )
        self.assertEqual(result.overall_status, OVERALL_PASSED)
        self.assertEqual(result.semantic_status, SEMANTIC_PASSED)
        self.assertEqual(result.verification_strength, STRENGTH_VERIFIED)
        self.assertTrue(all(check.passed for check in result.checks))

    def test_missing_stdout_marker_fails_the_case(self) -> None:
        case, temporary = _case(expected_stdout=("VERIFY PASS",))
        with temporary:
            result = _case_result(
                case,
                conversion_status=STAGE_PASSED,
                build_status=STAGE_PASSED,
                run_status=STAGE_PASSED,
                exit_code=0,
                stdout="VERIFY FAIL\n",
                limitations=(),
            )
        self.assertEqual(result.overall_status, OVERALL_FAILED)
        marker = next(
            check for check in result.checks if check.kind == CHECK_STDOUT_CONTAINS
        )
        self.assertFalse(marker.passed)

    def test_build_failure_blocks_before_the_checks(self) -> None:
        case, temporary = _case(expected_stdout=("VERIFY PASS",))
        with temporary:
            result = _case_result(
                case,
                conversion_status=STAGE_PASSED,
                build_status=STAGE_FAILED,
                run_status=STAGE_NOT_RUN,
                exit_code=None,
                stdout="",
                limitations=(),
            )
        self.assertEqual(result.overall_status, OVERALL_BLOCKED)
        self.assertTrue(all(not check.passed for check in result.checks))

    def test_compile_only_stops_after_a_successful_build(self) -> None:
        case, temporary = _case(compile_only=True)
        with temporary:
            result = _case_result(
                case,
                conversion_status=STAGE_PASSED,
                build_status=STAGE_PASSED,
                run_status=STAGE_NOT_RUN,
                exit_code=None,
                stdout="",
                limitations=(),
            )
        self.assertEqual(result.overall_status, OVERALL_PASSED)
        self.assertEqual(result.verification_strength, STRENGTH_BUILD_ONLY)
        self.assertEqual(result.checks, ())


class BuildCommandTests(unittest.TestCase):
    def test_build_command_carries_case_options_and_requirements(self) -> None:
        case, temporary = _case()
        with temporary:
            root = Path(case.source_root)
            adapted = root / "adapted"
            adapted.mkdir()
            (adapted / "input.cu").write_text("int main() { return 0; }\n", encoding="utf-8")
            include = root / "include"
            include.mkdir()
            command = _build_command(
                case,
                adapted=adapted,
                requirements={
                    "include_dirs": ["/overlay"],
                    "compile_definitions": ["CUDART_VERSION=12090"],
                },
                arch="gfx1201",
                binary=root / "input",
            )
        self.assertEqual(command[0], "hipcc")
        self.assertIn("--offload-arch=gfx1201", command)
        self.assertIn("-DCUDART_VERSION=12090", command)
        self.assertIn(str(adapted.resolve()), command)
        self.assertIn("/overlay", command)
        self.assertIn(str(adapted / "input.cu"), command)
        self.assertIn("-o", command)
        self.assertEqual(command[-1], str(root / "input"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
