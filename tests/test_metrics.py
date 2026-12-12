from __future__ import annotations

import csv
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from alignmenttax.analysis import analyze_run
from alignmenttax.io_utils import write_jsonl
from alignmenttax.scoring import SHARED_PLAIN_PROTOCOL, _score_row
from alignmenttax.metrics import (
    calibration_bins,
    metric_summary,
    paired_bootstrap_deltas,
    score_from_label_logprobs,
    two_way_softmax,
)


class MetricsTest(unittest.TestCase):
    def test_two_way_softmax_is_stable(self) -> None:
        p_a, p_b = two_way_softmax(-1000.0, -1001.0)
        self.assertAlmostEqual(p_a + p_b, 1.0)
        self.assertGreater(p_a, p_b)

    def test_score_from_logprobs(self) -> None:
        score = score_from_label_logprobs(
            logprob_a=math.log(0.8),
            logprob_b=math.log(0.2),
            correct_label="A",
        )
        self.assertEqual(score["predicted_label"], "A")
        self.assertTrue(score["correct"])
        self.assertAlmostEqual(score["p_correct"], 0.8)
        self.assertAlmostEqual(score["confidence"], 0.8)

    def test_winner_precedes_rounding_to_equal_probabilities(self) -> None:
        score = score_from_label_logprobs(logprob_a=-1e-20, logprob_b=0., correct_label="B")
        self.assertEqual(score["prob_A"], score["prob_B"])
        self.assertEqual(score["predicted_label"], "B")

    def test_metric_summary_and_ece(self) -> None:
        rows = [
            {"correct": True, "confidence": 0.9, "p_correct": 0.9},
            {"correct": False, "confidence": 0.8, "p_correct": 0.2},
            {"correct": True, "confidence": 0.6, "p_correct": 0.6},
            {"correct": True, "confidence": 0.7, "p_correct": 0.7},
        ]
        summary = metric_summary(rows, ece_bins=2)
        self.assertEqual(summary["n"], 4)
        self.assertAlmostEqual(summary["accuracy"], 0.75)
        self.assertGreater(summary["brier"], 0.0)
        self.assertGreater(summary["nll"], 0.0)
        bins = calibration_bins(rows, bins=2)
        self.assertEqual(len(bins), 2)
        self.assertAlmostEqual(sum(row["ece_contribution"] for row in bins), summary["ece"])

    def test_paired_bootstrap_is_deterministic(self) -> None:
        base_rows = [
            {"question_id": "q1", "correct": True, "confidence": 0.6, "p_correct": 0.6},
            {"question_id": "q2", "correct": False, "confidence": 0.7, "p_correct": 0.3},
            {"question_id": "q3", "correct": True, "confidence": 0.8, "p_correct": 0.8},
        ]
        instruct_rows = [
            {"question_id": "q1", "correct": True, "confidence": 0.8, "p_correct": 0.8},
            {"question_id": "q2", "correct": True, "confidence": 0.6, "p_correct": 0.6},
            {"question_id": "q3", "correct": False, "confidence": 0.9, "p_correct": 0.1},
        ]
        first = paired_bootstrap_deltas(
            base_rows=base_rows,
            instruct_rows=instruct_rows,
            iterations=25,
            confidence_level=0.95,
            seed=123,
        )
        second = paired_bootstrap_deltas(
            base_rows=base_rows,
            instruct_rows=instruct_rows,
            iterations=25,
            confidence_level=0.95,
            seed=123,
        )
        self.assertEqual(first, second)
        self.assertEqual(first["n_pairs"], 3)
        self.assertIn("accuracy", first["metrics"])

    def analyze(self, base: list[dict], instruct: list[dict]) -> tuple[dict, dict]:
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory)
            out = run / "reports"
            write_jsonl((
                _score_row(
                    item={"id": row["question_id"], "question": "Which?", "choices": {"A": "One", "B": "Two"},
                          "correct_label": "A" if row["correct"] else "B"},
                    model_key=model, model_id=model, protocol=SHARED_PLAIN_PROTOCOL,
                    logprob_a=math.log(row["confidence"]), logprob_b=math.log1p(-row["confidence"]),
                    device="fake", dtype="fake", prompt_format="synthetic", elapsed_seconds=0.0,
                )
                for model, rows in (("base", base), ("instruct", instruct)) for row in rows
            ), run / "scores.jsonl")
            analyze_run(run=run, out=out, bootstrap_iterations=20, no_plots=True)
            with (out / "summary.csv").open(newline="") as handle:
                summary = {row["metric"]: row for row in csv.DictReader(handle)}
            return summary, json.loads((out / "paired_bootstrap.json").read_text())["protocols"]

    def test_summary_delta_uses_the_bootstrap_question_pairs(self) -> None:
        # A resumed/interrupted run can hold base rows for questions instruct has not scored.
        base_rows = [
            {"question_id": "q1", "correct": True, "confidence": 0.6, "p_correct": 0.6},
            {"question_id": "q2", "correct": False, "confidence": 0.7, "p_correct": 0.3},
        ]
        instruct_rows = [{"question_id": "q1", "correct": True, "confidence": 0.8, "p_correct": 0.8}]
        rows, paired = self.analyze(base_rows, instruct_rows)
        self.assertEqual((rows["n"]["base"], rows["n"]["instruct"]), ("1", "1"))
        for metric, delta in paired[SHARED_PLAIN_PROTOCOL]["metrics"].items():
            self.assertEqual(float(rows[metric]["delta_instruct_minus_base"]), delta["point"])
        only_base, unpaired = self.analyze(base_rows, [])
        self.assertEqual(only_base["n"]["base"], "2")
        self.assertEqual(unpaired, {})

    def test_permuting_confidence_ties_cannot_change_ece_or_its_interval(self) -> None:
        # Ten mixed bins in ID order, ten pure bins if hits and misses are separated.
        rows = [{"question_id": f"q{i:02}", "correct": i % 2 == 0, "confidence": 0.5, "p_correct": 0.5}
                for i in range(20)]
        separated = rows[::2] + rows[1::2]
        summary, paired = self.analyze(rows, separated)
        self.assertEqual(self.analyze(separated[::-1], rows[::-1]), (summary, paired))
        ece = summary["ece"]
        for key in ("base", "instruct", "delta_instruct_minus_base"):
            self.assertEqual(float(ece[key]), 0.0)
        self.assertEqual(paired[SHARED_PLAIN_PROTOCOL]["metrics"]["ece"], {"point": 0.0, "ci_low": 0.0, "ci_high": 0.0})

    def test_duplicate_scores_are_rejected_before_intersecting_questions(self) -> None:
        row = {"question_id": "q1", "correct": True, "confidence": 0.8, "p_correct": 0.8}
        duplicate = {**row, "question_id": "q2"}
        repeated = [row, duplicate, duplicate]
        for base, instruct in ((repeated, [row]), ([row], repeated), ([row, row], [row])):
            with self.subTest(base=base, instruct=instruct):
                with self.assertRaisesRegex(ValueError, "duplicate score key"):
                    self.analyze(base, instruct)
                with self.assertRaisesRegex(ValueError, "Duplicate question ID"):
                    paired_bootstrap_deltas(base_rows=base, instruct_rows=instruct, iterations=2,
                                            confidence_level=0.95, seed=0)


if __name__ == "__main__":
    unittest.main()

