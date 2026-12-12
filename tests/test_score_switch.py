"""Question-level edge cases and read-only checks against the saved likelihoods."""
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from examples.score_switch.analyze import (
    HERE, _artifacts, analyze, events, expected_overlap, paired_sums, ranking_audit, tables, transitions,
)


class SwitchTest(unittest.TestCase):
    def test_already_correct_is_not_a_second_fix_or_an_opportunity(self):
        # Columns: plain label, plain text, chat label, chat text. Each tuple is (base, instruct).
        fix, miss, right, loss = (0, 1), (0, 0), (1, 1), (1, 0)
        hits = np.array([
            [fix, right, fix, right],
            [fix, loss, fix, loss],
            [fix, miss, fix, fix],
            [miss, fix, fix, fix],
            [fix, fix, fix, miss],
            [fix, fix, fix, fix],
        ], dtype=bool)
        state = transitions(hits)
        flags = events(state)
        self.assertEqual(tables(state)["plain"][1], [1, 2, 1, 1])
        self.assertEqual(flags["label_fixes"].sum(), 5)
        self.assertEqual(flags["eligible_label"].sum(), 3)
        self.assertEqual(flags["kept_chat_text"].sum(), 2)
        self.assertEqual(flags["both_plain"].sum(), 2)
        self.assertEqual(flags["all_four"].sum(), 1)

    def test_independence_reference_stays_within_pair_even_if_one_has_no_double_misses(self):
        labels = np.array([[1., 2.], [0., 2.]])
        texts = np.array([[1., 0.], [0., 1.]])
        risk = np.array([[2., 2.], [0., 3.]])
        np.testing.assert_allclose(expected_overlap(labels, texts, risk), [0.5, 2 / 3])

    def test_repeated_questions_stay_paired_across_models_and_draw_chunks(self):
        # Compare multiplicity-weighted sums with literal row resampling, including duplicates.
        gains = np.array([[[1, -1], [0, 1]], [[0, 0], [-1, 0]], [[-1, 0], [1, -1]]])
        eligible = np.array([[1, 0], [0, 1], [1, 1]], dtype=bool)
        sums = paired_sums({"gains": gains, "eligible": eligible}, draws=301, seed=81)
        rows = np.random.default_rng(81).integers(3, size=(301, 3))
        np.testing.assert_array_equal(sums["gains"][1:], gains[rows].sum(axis=1))
        np.testing.assert_array_equal(sums["eligible"][1:], eligible[rows].sum(axis=1))

    def test_saturation_reverses_the_comparison_with_random_order(self):
        report = ranking_audit()
        raw, scaled = report["raw"], report["temperature"]
        self.assertEqual((report["calibration_n"], report["test_n"]), (398, 381))
        self.assertEqual(report["distinct_margins"], report["test_n"])
        self.assertEqual((raw["rounded_to_one"], scaled["rounded_to_one"]), (27, 0))
        self.assertLess(raw["archived_aurc"], report["random_aurc"])
        self.assertGreater(raw["margin_aurc"], report["random_aurc"])
        self.assertAlmostEqual(raw["margin_aurc"], scaled["margin_aurc"], places=12)
        self.assertAlmostEqual(raw["margin_aurc"], scaled["archived_aurc"], places=12)

    def test_saved_scores_reproduce_the_example_and_both_figures(self):
        for filename, content in _artifacts(*analyze()).items():
            with self.subTest(filename=filename):
                self.assertEqual((HERE / filename).read_bytes(), content)
