"""Regression checks that invalid predictions cannot silently pass validation."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from validate_streaming import compare, write_results


class ValidationFailureTests(unittest.TestCase):
    def test_float32_rounding_is_accepted(self):
        reference = torch.ones(32)
        self.assertTrue(compare(reference + 1e-6, reference)["passed"])

    def test_bad_predictions_fail_and_preserve_diagnostics(self):
        reference = torch.ones(32)
        bad_predictions = {
            "amplitude": torch.full((32,), 2.0),
            "length": torch.ones(31),
            "shape": torch.ones(1, 32),
            "nan": torch.full((32,), float("nan")),
            "infinity": torch.full((32,), float("inf")),
            "empty": torch.empty(0),
        }
        for name, prediction in bad_predictions.items():
            with self.subTest(name=name), tempfile.TemporaryDirectory() as tmp:
                result = compare(prediction, reference)
                self.assertFalse(result["passed"])
                path = Path(tmp) / "results.json"
                with redirect_stdout(io.StringIO()), self.assertRaises(SystemExit) as error:
                    write_results({"checks": {name: result}}, path)
                self.assertIn(name, str(error.exception))
                saved = json.loads(path.read_text())
                self.assertEqual(saved["validation"]["failed_checks"], [name])
                self.assertFalse(saved["validation"]["passed"])
                self.assertNotIn("NaN", path.read_text())
                self.assertNotIn("Infinity", path.read_text())

    def test_nonfinite_reference_is_also_rejected(self):
        self.assertFalse(compare(torch.ones(32),
                                 torch.full((32,), float("nan")))["passed"])

    def test_silent_output_is_valid_and_json_safe(self):
        result = compare(torch.zeros(32), torch.zeros(32))
        self.assertTrue(result["passed"])
        json.dumps(result, allow_nan=False)

    def test_exact_prefix_checks_reject_small_changes(self):
        self.assertFalse(compare(torch.ones(32) + 1e-6, torch.ones(32),
                                 tolerance=0)["passed"])

    def test_successful_report_returns_normally(self):
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            path = Path(tmp) / "results.json"
            write_results({"checks": {"identical": compare(torch.ones(32),
                                                         torch.ones(32))}}, path)
            self.assertTrue(json.loads(path.read_text())["validation"]["passed"])


if __name__ == "__main__":
    unittest.main()
