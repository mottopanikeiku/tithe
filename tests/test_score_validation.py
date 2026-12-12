from __future__ import annotations

import csv
import gzip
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

from alignmenttax import scoring
from alignmenttax.cli import main
from alignmenttax.io_utils import write_json, write_jsonl


class SavedScoresTest(unittest.TestCase):
    """Exercise the CLI with fixed likelihoods, never a model or synthetic scorer."""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.scores = self.root / "run" / "scores.jsonl"
        self.sidecar = self.scores.with_name("run_metadata.json")
        self.report = self.root / "report"
        self.config_path = self.root / "config.json"
        dataset = self.root / "questions.jsonl"
        questions = [
            {"id": str(i) if i % 2 else i, "question": f"Question {i}?", "category": "one",
             "choices": {"A": "Yes", "B": "No"}, "correct_label": "A"} for i in range(24)
        ]
        write_jsonl(questions, dataset)
        protocol = scoring.NATIVE_PROMPT_PROTOCOL
        self.config = {
            "models": {"base": {"model_id": "base", "revision": "a" * 40},
                       "instruct": {"model_id": "instruct", "revision": "b" * 40}},
            "dataset": {"path": str(dataset), "seed": 0},
            "scoring": {"protocols": [protocol]},
            "analysis": {"ece_bins": 1},
        }
        write_json(self.config, self.config_path)
        digest = hashlib.sha256(dataset.read_bytes()).hexdigest()
        run = scoring._run_fingerprint(True, digest, scoring._scoring_spec(self.config, fake=True))
        self.metadata = {"config": self.config, "fake": True, "protocols": [protocol],
                         "score_file": self.scores.name, "dataset_sha256": digest, "run_sha256": run}
        write_json(self.metadata, self.sidecar)
        self.rows = []
        for model, checkpoint in self.config["models"].items():
            for i, item in enumerate(questions):
                hit = (i < 7 or i in (13, 14)) if model == "base" else i < 5
                row = scoring._score_row(
                    item=item, model_key=model, model_id=model, model_revision=checkpoint["revision"],
                    protocol=protocol, device="fake", dtype="fake", prompt_format="synthetic",
                    logprob_a=-1.0 if hit else -81.0, logprob_b=-41.0 if hit else -1.0,
                    elapsed_seconds=0.0, label_token_counts={"A": 1, "B": 1},
                )
                self.rows.append(dict(row, run_sha256=run))
        write_jsonl(self.rows, self.scores)
        for name in ("fake_score_records", "transformer_score_records"):
            guard = patch.object(scoring, name, side_effect=AssertionError("unexpected scoring"))
            guard.start()
            self.addCleanup(guard.stop)

    def score_args(self, out):
        return ["score", "--config", str(self.config_path), "--out", str(out)]

    def report_args(self, command):
        options = ["--no-plots", "--bootstrap-iterations", "3"] if command == "analyze" else []
        return [command, "--run", str(self.scores), "--out", str(self.report), *options]

    def reject_all(self, reason):
        before = {path: path.read_bytes() for path in self.scores.parent.iterdir()}
        for args in (self.report_args("analyze"), self.report_args("calibrate"),
                     [*self.score_args(self.scores), "--fake", "--resume"]):
            with self.subTest(command=args[0]):
                with self.assertRaisesRegex(ValueError, reason):
                    main(args)
                self.assertFalse(self.report.exists())
                self.assertEqual({path: path.read_bytes() for path in self.scores.parent.iterdir()}, before)

    def test_interrupted_prefix_uses_only_the_thirteen_pairs_everywhere(self):
        # All 24 base scores (9 hits) and the first 13 instruct scores (5 hits).
        # The paired base has 7 hits: using all 24 would reverse the sign.
        self.rows[0]["question_id"] = 0  # integer ID in one row, string in its mate
        write_jsonl(self.rows[:37], self.scores)
        main(self.report_args("analyze"))
        with (self.report / "summary.csv").open(newline="") as handle:
            summary = {row["metric"]: row for row in csv.DictReader(handle)}
        with (self.report / "category_breakdown.csv").open(newline="") as handle:
            category, = csv.DictReader(handle)
        with (self.report / "calibration_tables.csv").open(newline="") as handle:
            self.assertEqual([int(row["n"]) for row in csv.DictReader(handle)], [13, 13])
        self.assertEqual((category["n_base"], category["n_instruct"]), ("13", "13"))
        self.assertAlmostEqual(float(category["delta_accuracy"]), -2 / 13)
        self.assertAlmostEqual(float(summary["nll"]["base"]), 6 * 80 / 13)
        bootstrap = json.loads((self.report / "paired_bootstrap.json").read_text())
        for metric, estimate in bootstrap["protocols"][scoring.NATIVE_PROMPT_PROTOCOL]["metrics"].items():
            self.assertEqual(float(category[f"delta_{metric}"]), estimate["point"])
            self.assertEqual(float(summary[metric]["delta_instruct_minus_base"]), estimate["point"])
        main(self.report_args("calibrate"))
        for name in ("analysis_manifest.json", "stage2_calibration_manifest.json"):
            provenance = json.loads((self.report / name).read_text())["score_provenance"]
            self.assertEqual(provenance["run_sha256"], self.metadata["run_sha256"])

    def test_complete_resume_normalizes_integer_ids_but_never_trusts_the_outcomes(self):
        before = self.scores.read_bytes()
        main([*self.score_args(self.scores), "--fake", "--resume"])
        self.assertEqual(self.scores.read_bytes(), before)
        self.assertEqual(json.loads(self.sidecar.read_text())["score_rows_skipped"], 48)
        for row in self.rows[:24]:
            row["correct"] = not row["correct"]
        write_jsonl(self.rows, self.scores)
        self.reject_all("correct disagrees")

    def test_every_reader_rejects_corrupt_or_conflicting_observations(self):
        last = self.rows[-1]
        for field, value, reason in (
            ("correct", not last["correct"], "correct"), ("correct", 0, "correct"),
            ("predicted_label", "A", "predicted_label"), ("confidence", 0.5, "confidence"),
            ("p_correct", 1.0, "p_correct"), ("prob_B", 0.0, "prob_B"), ("prob_A", 0.0, "prob_A"),
            ("normalized_logprob_A", math.log(1e-12), "normalized_logprob_A"),
            ("score_schema", "unknown", "score_schema"),
            ("raw_logprob_B", math.nan, "finite"), ("raw_logprob_A", True, "finite"),
            ("question", "Another question?", "candidates"), ("category", "two", "candidates"),
            ("choices", {"A": "No", "B": "Yes"}, "candidates"), ("correct_label", "B", "candidates"),
            ("model_revision", "a" * 40, "revision"), ("device", "cpu", "fake"),
        ):
            with self.subTest(field=field):
                write_jsonl([*self.rows[:-1], {**last, field: value}], self.scores)
                self.reject_all(reason)
        write_jsonl([*self.rows, dict(self.rows[0], question_id=0)], self.scores)
        self.reject_all("duplicate score key")

    def test_mixed_assignment_runs_and_missing_fingerprints_cannot_fall_back_to_legacy(self):
        config = dict(self.config, dataset=dict(self.config["dataset"], seed=1))
        other = scoring._run_fingerprint(True, self.metadata["dataset_sha256"], scoring._scoring_spec(config, fake=True))
        mixed = [*self.rows[:24], *(dict(row, run_sha256=other) for row in self.rows[24:])]
        write_jsonl(mixed, self.scores)
        self.reject_all("unverifiable run")
        del self.rows[-1]["run_sha256"]
        write_jsonl(self.rows, self.scores)
        self.reject_all("unverifiable run")
        self.sidecar.unlink()
        self.reject_all("run_metadata")

    def test_legacy_assignments_must_agree_even_if_predictions_are_internally_consistent(self):
        for row in self.rows:
            del row["run_sha256"]
        row = self.rows[-1]
        row.update(choices={"A": "No", "B": "Yes"}, correct_label="B", correct=True, p_correct=row["prob_B"])
        write_jsonl(self.rows, self.scores)
        self.sidecar.unlink()
        for command in ("analyze", "calibrate"):
            with self.assertRaisesRegex(ValueError, "candidates"):
                main(self.report_args(command))
            self.assertFalse(self.report.exists())

    def test_new_log_scores_keep_the_tail_and_legacy_rows_still_replay(self):
        self.assertEqual(self.rows[-1]["normalized_logprob_A"], -80.0)
        for row in self.rows:
            del row["score_schema"], row["run_sha256"]
            for label in "AB":
                row[f"normalized_logprob_{label}"] = math.log(max(row[f"prob_{label}"], 1e-12))
        write_jsonl(self.rows, self.scores)
        self.sidecar.unlink()
        rows, _, provenance = scoring.read_score_run(self.scores)
        self.assertEqual(provenance["status"], "legacy_unfingerprinted")
        self.assertEqual(min(r["log_p_correct"] for r in rows), -80.0)

    def test_resuming_a_linked_copy_cannot_replace_another_runs_settings(self):
        saved = self.root / "saved"
        saved.mkdir()
        metadata = saved / self.sidecar.name
        metadata.hardlink_to(self.sidecar)
        archived = saved / "scores.jsonl.gz"
        archived.write_bytes(gzip.compress(self.scores.read_bytes()))
        self.config["analysis"]["ece_bins"] = 10
        write_json(self.config, self.config_path)
        for path in (self.sidecar, self.scores):
            if path == self.scores:
                self.sidecar.unlink()
                write_json(self.metadata, self.sidecar)
                (saved / "scores.copy").hardlink_to(path)
            for target in (self.scores, self.scores.parent / "new" / ".." / self.scores.name):
                with self.assertRaisesRegex(ValueError, "linked"):
                    main([*self.score_args(target), "--fake", "--resume"])
                self.assertFalse((self.scores.parent / "new").exists())
                self.assertEqual(scoring.read_score_run(archived)[1]["ece_bins"], 1)

    def test_a_compressed_run_keeps_its_analysis_settings(self):
        compressed = self.scores.with_suffix(".jsonl.gz")
        compressed.write_bytes(gzip.compress(self.scores.read_bytes()))
        for path in (compressed, self.scores, self.scores.parent):
            with self.assertRaisesRegex(ValueError, "Both compressed"):
                scoring.read_score_run(path)
        self.scores.unlink()
        before = self.sidecar.read_bytes()
        self.config["analysis"]["ece_bins"] = 10
        write_json(self.config, self.config_path)
        for mode in ([], ["--resume"]):
            with self.assertRaisesRegex(ValueError, "compressed sibling"):
                main([*self.score_args(self.scores), "--fake", *mode])
        self.assertFalse(self.scores.exists())
        self.assertEqual(self.sidecar.read_bytes(), before)
        self.assertEqual(scoring.read_score_run(compressed)[1]["ece_bins"], 1)

    def test_sibling_cannot_replace_metadata_or_change_report_settings(self):
        before = self.sidecar.read_bytes()
        sibling = self.scores.with_name("second.jsonl")
        with self.assertRaisesRegex(ValueError, "another score file"):
            main([*self.score_args(sibling), "--fake"])
        self.assertFalse(sibling.exists())
        self.assertEqual(self.sidecar.read_bytes(), before)
        self.config["analysis"]["ece_bins"] = 10
        write_json(dict(self.metadata, score_file=sibling.name), self.sidecar)
        self.reject_all("another score file")
        self.config["models"]["base"]["tokenizer_revision"] = "c" * 40
        write_json(self.metadata, self.sidecar)
        self.reject_all("fingerprint")

    def test_real_runs_require_model_and_tokenizer_commits_before_opening_outputs(self):
        out = self.root / "new" / "scores.jsonl"
        for field, revision in (("revision", "main"), ("tokenizer_revision", "v1"), ("revision", "abc123")):
            with self.subTest(field=field, revision=revision):
                config = dict(self.config, models={"base": dict(self.config["models"]["base"], **{field: revision})})
                write_json(config, self.config_path)
                with self.assertRaisesRegex(ValueError, "40-hex"):
                    main(self.score_args(out))
                self.assertFalse(out.parent.exists())

    def test_historical_rows_are_readable_but_not_resumable(self):
        write_jsonl(({key: value for key, value in row.items() if key != "run_sha256"} for row in self.rows), self.scores)
        write_json({"fake": True, "config": self.config}, self.sidecar)
        main(self.report_args("analyze"))
        manifest = json.loads((self.report / "analysis_manifest.json").read_text())
        self.assertEqual(manifest["score_provenance"]["status"], "legacy_unfingerprinted")
        with self.assertRaisesRegex(ValueError, "dataset fingerprint"):
            main([*self.score_args(self.scores), "--fake", "--resume"])
