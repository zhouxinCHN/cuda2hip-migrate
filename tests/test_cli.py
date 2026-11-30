from __future__ import annotations

import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from rocm10_samples_compat.cli import build_parser, main
from rocm10_samples_compat.spec import SpecError


def _passing_run(spec: object, checkout: object, *, artifacts_root: Path, arch: str | None):
    del checkout, artifacts_root, arch
    name = str(spec)
    return SimpleNamespace(
        sample=name,
        status="rule-fixed",
        c1=True,
        c2=True,
        c3=True,
        evidence={"blocked_at": None},
        directory=Path("/tmp") / name,
    )


class CliTests(unittest.TestCase):
    def test_list_batches(self) -> None:
        output = io.StringIO()
        with redirect_stdout(output):
            self.assertEqual(main(["list-batches", "--json"]), 0)
        batches = json.loads(output.getvalue())
        self.assertEqual(batches["P0_baseline"], 6)
        self.assertEqual(batches["P1_probes"], 3)

    def test_list_p0_samples(self) -> None:
        output = io.StringIO()
        with redirect_stdout(output):
            self.assertEqual(main(["list-samples", "--batch", "P0_baseline"]), 0)
        names = output.getvalue().splitlines()
        self.assertEqual(names[0], "deviceQuery")
        self.assertIn("scalarProd", names)

    def test_show_manifest(self) -> None:
        output = io.StringIO()
        with redirect_stdout(output):
            self.assertEqual(main(["show-manifest"]), 0)
        data = json.loads(output.getvalue())
        self.assertEqual(data["fixed_decisions"]["target_rocm"], "10.0.0")

    def test_verify_checkout_accepts_checkout_option(self) -> None:
        """The parser must define --checkout, not fail with AttributeError."""
        with tempfile.TemporaryDirectory() as directory:
            errors = io.StringIO()
            with redirect_stderr(errors):
                code = main(["verify-checkout", "--checkout", directory])
            self.assertEqual(code, 1)
            self.assertIn("not a git checkout", errors.getvalue())

    def test_run_sample_without_spec_returns_failure(self) -> None:
        output = io.StringIO()
        errors = io.StringIO()
        with (
            mock.patch("rocm10_samples_compat.cli.verify_checkout"),
            mock.patch(
                "rocm10_samples_compat.cli.load_spec",
                side_effect=SpecError("no spec"),
            ),
            redirect_stdout(output),
            redirect_stderr(errors),
        ):
            code = main(["run-sample", "--sample", "missing", "--json"])
        self.assertEqual(code, 1)
        self.assertIn("SKIP missing", errors.getvalue())
        self.assertEqual(
            json.loads(output.getvalue()),
            [
                {
                    "sample": "missing",
                    "status": "skipped",
                    "reason": "no spec",
                    "c1": False,
                    "c2": False,
                    "c3": False,
                    "blocked_at": "spec",
                    "evidence": None,
                }
            ],
        )

    def test_batch_with_only_skipped_samples_returns_failure(self) -> None:
        output = io.StringIO()
        errors = io.StringIO()
        with (
            mock.patch("rocm10_samples_compat.cli.verify_checkout"),
            mock.patch(
                "rocm10_samples_compat.cli.load_spec",
                side_effect=SpecError("no spec"),
            ),
            redirect_stdout(output),
            redirect_stderr(errors),
        ):
            code = main(["run-batch", "--batch", "P0_baseline", "--json"])
        self.assertEqual(code, 1)
        results = json.loads(output.getvalue())
        self.assertEqual(len(results), 6)
        self.assertTrue(all(row["status"] == "skipped" for row in results))
        self.assertTrue(all(row["c3"] is False for row in results))
        self.assertEqual(errors.getvalue().count("SKIP "), 6)

    def test_batch_preserves_skipped_rows_next_to_passing_samples(self) -> None:
        def load(name: str) -> str:
            if name == "deviceQuery":
                return name
            raise SpecError("no spec")

        output = io.StringIO()
        errors = io.StringIO()
        with (
            mock.patch("rocm10_samples_compat.cli.verify_checkout"),
            mock.patch("rocm10_samples_compat.cli.load_spec", side_effect=load),
            mock.patch("rocm10_samples_compat.cli.run_sample", side_effect=_passing_run),
            redirect_stdout(output),
            redirect_stderr(errors),
        ):
            code = main(["run-batch", "--batch", "P0_baseline", "--json"])
        self.assertEqual(code, 1)
        results = json.loads(output.getvalue())
        self.assertEqual(len(results), 6)
        self.assertEqual(results[0]["status"], "rule-fixed")
        self.assertTrue(results[0]["c3"])
        self.assertTrue(all(row["status"] == "skipped" for row in results[1:]))

    def test_batch_without_skips_and_all_passing_returns_success(self) -> None:
        output = io.StringIO()
        with (
            mock.patch("rocm10_samples_compat.cli.verify_checkout"),
            mock.patch("rocm10_samples_compat.cli.load_spec", side_effect=lambda name: name),
            mock.patch("rocm10_samples_compat.cli.run_sample", side_effect=_passing_run),
            redirect_stdout(output),
        ):
            code = main(["run-batch", "--batch", "P0_baseline", "--json"])
        self.assertEqual(code, 0)
        results = json.loads(output.getvalue())
        self.assertTrue(all(row["c3"] for row in results))

    def test_convert_separates_configure_control_from_output(self) -> None:
        parser = build_parser()
        default = parser.parse_args(
            ["convert", "--input", "in", "--output", "out"]
        )
        self.assertTrue(default.auto_configure)
        self.assertEqual(default.configure_arg, [])
        disabled = parser.parse_args(
            [
                "convert",
                "--input",
                "in",
                "--output",
                "out",
                "--no-configure",
                "--configure-arg=-DFEATURE=ON",
            ]
        )
        self.assertFalse(disabled.auto_configure)
        self.assertEqual(disabled.configure_arg, ["-DFEATURE=ON"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
