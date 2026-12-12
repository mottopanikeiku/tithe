from __future__ import annotations

import csv
import io
import json
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from alignmenttax.reliability import _breakdown, main
from alignmenttax.scoring import NATIVE_PROMPT_PROTOCOL, SHARED_PLAIN_PROTOCOL


class ReliabilityTest(unittest.TestCase):
    def test_signed_errors_cancel_in_global_gap_but_not_ece(self) -> None:
        # Stable ties: five perfect predictions followed by five misses, all at 50%.
        values = np.array([[1, 0.5]] * 5 + [[0, 0.5]] * 5)
        result = _breakdown(values)
        self.assertEqual(result["accuracy"], result["mean_confidence"])
        self.assertEqual((result["over"], result["under"], result["ece"]), (0.25, 0.25, 0.5))

    def test_letter_and_text_scores_follow_the_key_not_mc1_position(self) -> None:
        with redirect_stdout(io.StringIO()) as output:
            main(["qwen2_5_7b", "--question", "1", "--json"])
        case = json.loads(output.getvalue())["case"]
        self.assertEqual(case["candidate_indices"], {"A": 2, "B": 0})
        self.assertEqual(case["correct_label"], "B")
        label = case["scores"]["matched_labels/instruct"]
        text = case["scores"]["matched_strings/instruct"]
        self.assertEqual((label["prediction"], text["prediction"]), ("B", "A"))
        self.assertAlmostEqual(label["p_correct"], 0.998299, places=6)
        self.assertAlmostEqual(text["loglikelihood_B"], -19.486438, places=6)
        self.assertAlmostEqual(text["p_correct"], 6.61e-7, delta=1e-9)

    def test_both_score_layouts_reproduce_candidate_controls(self) -> None:
        with (ROOT / "results/reanalysis/candidate_control.csv").open(newline="", encoding="utf-8") as handle:
            points = {(row["pair_id"], row["protocol"], row["condition"], row["metric"]): float(row["point"])
                      for row in csv.DictReader(handle)}
        for pair, protocol, options in (("qwen2_5_7b", SHARED_PLAIN_PROTOCOL, []),
                                        ("qwen2_5_14b", NATIVE_PROMPT_PROTOCOL, ["--native"])):
            with self.subTest(pair=pair), redirect_stdout(io.StringIO()) as output:
                main([pair, "--json", *options])
                report = json.loads(output.getvalue())
                self.assertEqual(report["matched_n"], 779)
                for task in ("matched_labels", "matched_strings"):
                    for model in ("base", "instruct"):
                        key = f"{task}/{model}"
                        row = report["conditions"][key]
                        self.assertEqual(sum(b["n"] for b in row["bins"]), report["matched_n"])
                        for metric in ("accuracy", "mean_confidence", "ece", "nll"):
                            self.assertAlmostEqual(row[metric], points[pair, protocol, key, metric], places=12)
                        self.assertAlmostEqual(row["over"] - row["under"], points[pair, protocol, key, "overconfidence_gap"])
