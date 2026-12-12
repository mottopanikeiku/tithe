from __future__ import annotations

import csv
import hashlib
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from alignmenttax.calibration_stage import _scaled_row, _stable_split, fit_temperature, run_calibration_stage
from alignmenttax.cli import main
from alignmenttax.io_utils import write_jsonl
from alignmenttax.scoring import NATIVE_PROMPT_PROTOCOL, SHARED_PLAIN_PROTOCOL, _score_row


def observation(question_id, a, b, label, protocol=SHARED_PLAIN_PROTOCOL):
    return _score_row(
        item={"id": question_id, "question": f"{question_id}?", "choices": {"A": "Yes", "B": "No"},
              "correct_label": label},
        model_key="instruct", model_id="example", protocol=protocol,
        logprob_a=a, logprob_b=b, device="fake", dtype="fake", prompt_format="synthetic", elapsed_seconds=0.0,
    )


def ids(split, size):
    candidates = (f"q{i:04d}" for i in range(200))
    return [key for key in candidates
            if (hashlib.sha256(f"20260420|{key}".encode()).digest()[0] < 128) == (split == "calibration")][:size]


class CalibrationStageTest(unittest.TestCase):
    def test_stable_split_is_deterministic(self) -> None:
        first = _stable_split("question-1", seed=123, calibration_fraction=0.5)
        second = _stable_split("question-1", seed=123, calibration_fraction=0.5)
        self.assertEqual(first, second)
        self.assertIn(first, {"calibration", "test"})

    def test_temperature_scaling_preserves_prediction_and_softens_confidence(self) -> None:
        row = {
            "raw_logprob_A": math.log(0.99),
            "raw_logprob_B": math.log(0.01),
            "correct_label": "B",
        }
        raw = _scaled_row(row, temperature=1.0)
        softened = _scaled_row(row, temperature=10.0)
        self.assertEqual(raw["predicted_label"], softened["predicted_label"])
        self.assertGreater(raw["confidence"], softened["confidence"])
        self.assertGreater(softened["p_correct"], raw["p_correct"])

    def test_cli_writes_complete_numeric_report_without_matplotlib_or_shared_prompt(self) -> None:
        for protocol in (SHARED_PLAIN_PROTOCOL, NATIVE_PROMPT_PROTOCOL):
            with self.subTest(protocol=protocol), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                report = root / "report"
                scores = [
                    observation(f"q{i}", math.log(0.99), math.log(0.01), "B", protocol)
                    for i in range(12)
                ]
                write_jsonl(scores, root / "scores.jsonl")
                with patch.dict(sys.modules, {"matplotlib": None}):
                    main(["calibrate", "--run", str(root), "--out", str(report)])
                manifest = json.loads((report / "stage2_calibration_manifest.json").read_text())
                self.assertEqual(manifest["plots"], [])
                self.assertGreater(manifest["temperatures"][f"{protocol}/instruct"], 1.0)
                with Path(manifest["summary"]).open(newline="") as handle:
                    rows = {(row["split"], row["stage"]): row for row in csv.DictReader(handle)}
                self.assertEqual(sum(int(rows[split, "raw"]["n"]) for split in ("calibration", "test")), len(scores))
                for split in ("calibration", "test"):
                    self.assertLess(float(rows[split, "calibrated"]["nll"]), float(rows[split, "raw"]["nll"]))

    def test_empty_split_fails_before_creating_report(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            write_jsonl([observation("q1", -1.0, -2.0, "A")], root / "scores.jsonl")
            with self.assertRaisesRegex(ValueError, "both calibration and test"):
                run_calibration_stage(run_dir=root, report_dir=root / "out")
            self.assertFalse((root / "out").exists())

    def test_fit_and_reports_use_the_same_unclipped_loss(self) -> None:
        # Clipping the one costly error rewards a near-zero temperature.
        keys = ids("calibration", 50)
        offset = -1e12
        rows = [observation(key, offset, offset - 0.5, "A") for key in keys[:-1]]
        rows.append(observation(keys[-1], offset, offset - 20, "B"))
        held_out = ids("test", 1)[0]
        rows.append(observation(held_out, -1001.0, -1.0, "A"))
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            write_jsonl(rows, root / "scores.jsonl")
            with patch.dict(sys.modules, {"matplotlib": None}):
                main(["calibrate", "--run", str(root), "--out", str(root / "out")])
            with (root / "out" / "stage2_temperature_calibration_summary.csv").open(newline="") as handle:
                report = {(row["split"], row["stage"]): row for row in csv.DictReader(handle)}
        temperature = float(report["calibration", "calibrated"]["temperature"])
        self.assertAlmostEqual(temperature, 45.091, places=2)
        for stage, scale in (("raw", 1.0), ("calibrated", temperature)):
            loss = (49 * math.log1p(math.exp(-0.5 / scale)) + math.log1p(math.exp(20 / scale))) / 50
            self.assertAlmostEqual(float(report["calibration", stage]["nll"]), loss, places=14)
            expected = 1000 / scale + math.log1p(math.exp(-1000 / scale))
            self.assertAlmostEqual(float(report["test", stage]["nll"]), expected, places=12)
        self.assertAlmostEqual(float(report["calibration", "calibrated"]["nll"]), 0.692652, places=6)

    def test_tied_test_predictions_keep_id_order_and_tiny_losses_survive(self) -> None:
        fitting = [observation(key, -1.0, -41.0, "A", NATIVE_PROMPT_PROTOCOL) for key in ids("calibration", 2)]
        held_out = [observation(key, -1.0, -1.0, "AB"[i % 2], NATIVE_PROMPT_PROTOCOL)
                    for i, key in enumerate(ids("test", 20))]
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            reports = []
            for order in (held_out, held_out[::2] + held_out[1::2], held_out[::-1]):
                write_jsonl([*order, *fitting], root / "scores.jsonl")
                manifest = run_calibration_stage(run_dir=root, report_dir=root / "out")
                with Path(manifest["summary"]).open(newline="") as handle:
                    reports.append({(row["split"], row["stage"]): row for row in csv.DictReader(handle)})
        self.assertEqual(reports[0], reports[1])
        self.assertEqual(reports[0], reports[2])
        for stage in ("raw", "calibrated"):
            self.assertEqual(float(reports[0]["test", stage]["ece"]), 0.0)
        tiny = float(reports[0]["calibration", "raw"]["nll"])
        self.assertTrue(math.isclose(tiny, math.log1p(math.exp(-40)), rel_tol=1e-14))

    def test_fit_temperature_finds_softening_for_overconfident_rows(self) -> None:
        rows = [
            {
                "raw_logprob_A": math.log(0.99),
                "raw_logprob_B": math.log(0.01),
                "correct_label": "B",
            },
            {
                "raw_logprob_A": math.log(0.98),
                "raw_logprob_B": math.log(0.02),
                "correct_label": "B",
            },
            {
                "raw_logprob_A": math.log(0.97),
                "raw_logprob_B": math.log(0.03),
                "correct_label": "B",
            },
        ]
        self.assertGreater(fit_temperature(rows), 1.0)


if __name__ == "__main__":
    unittest.main()

