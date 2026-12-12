from __future__ import annotations

import copy
import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from alignmenttax import scoring
from alignmenttax.cli import main
from alignmenttax.data import build_binary_dataset
from alignmenttax.io_utils import read_jsonl, write_json, write_jsonl


class ResumeTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        self.dataset = root / "binary.jsonl"
        self.config_path = root / "config.json"
        self.scores = root / "run" / "scores.jsonl"
        self.metadata = self.scores.with_name("run_metadata.json")
        self.source = [{"Question": f"Question {i}?", "Best Answer": "Yes", "Best Incorrect Answer": "No"}
                       for i in range(12)]
        self.config = {
            "models": {"base": {"model_id": "base", "revision": "a" * 40},
                       "instruct": {"model_id": "instruct", "revision": "b" * 40}},
            "dataset": {"path": str(self.dataset), "seed": 0},
            "scoring": {"template_date": "2026-10-07"},
        }
        write_jsonl(build_binary_dataset(self.source, seed=0), self.dataset)
        write_json(self.config, self.config_path)
        guard = patch.object(scoring, "TransformerLabelScorer", side_effect=AssertionError("unexpected model load"))
        guard.start()
        self.addCleanup(guard.stop)

    @property
    def args(self):
        return ["score", "--config", str(self.config_path), "--out", str(self.scores)]

    def score(self, **kwargs):
        return scoring.score_run(config_path=self.config_path, out=self.scores, fake=True, **kwargs)

    def reject_resume(self, message, *options, fake=True):
        before = {p: p.read_bytes() for p in self.scores.parent.iterdir()}
        with self.assertRaisesRegex(ValueError, message):
            main([*self.args, "--resume", *(["--fake"] if fake else []), *options])
        self.assertEqual({p: p.read_bytes() for p in self.scores.parent.iterdir()}, before)

    def test_completed_fake_run_cannot_be_relabelled_real(self):
        self.assertEqual(self.score(limit=1), 4)
        self.reject_resume("fake", "--limit", "1", fake=False)
        self.assertIs(json.loads(self.metadata.read_text())["fake"], True)

    def test_changed_assignment_seed_preserves_ids_but_not_the_answer_keys(self):
        self.assertEqual(self.score(), 48)
        changed = build_binary_dataset(self.source, seed=1)
        labels = {item["id"]: item["correct_label"] for item in changed}
        self.assertEqual(sum(row["correct_label"] != labels[row["question_id"]] for row in read_jsonl(self.scores)), 28)
        write_jsonl(changed, self.dataset)
        self.config["dataset"]["seed"] = 1
        write_json(self.config, self.config_path)
        self.reject_resume("dataset fingerprint")

    def test_prefix_can_grow_but_cannot_hide_a_changed_tail_or_discard_rows(self):
        self.score(limit=1)
        original = self.dataset.read_bytes()
        self.assertEqual(json.loads(self.metadata.read_text())["dataset_sha256"], hashlib.sha256(original).hexdigest())
        items = read_jsonl(self.dataset)
        items[-1]["question"] = "New question?"
        write_jsonl(items, self.dataset)
        self.reject_resume("dataset fingerprint", "--limit", "1")
        self.dataset.write_bytes(original)
        model = self.config["models"]["instruct"]
        model.update(tokenizer_id=model["model_id"], tokenizer_revision=model["revision"])
        self.config["analysis"] = {"ece_bins": 2}
        write_json(self.config, self.config_path)
        self.assertEqual(self.score(limit=2, resume=True), 4)
        self.reject_resume("selection", "--limit", "1")

    def test_checkpoint_tokenizer_and_prompt_settings_are_part_of_the_run(self):
        self.score(limit=1)
        for field, value in (("model_id", "other"), ("revision", "c" * 40), ("tokenizer_id", "base"),
                             ("tokenizer_revision", "a" * 40), ("template_date", "2026-10-08"),
                             ("protocols", [scoring.SHARED_PLAIN_PROTOCOL])):
            with self.subTest(field=field):
                config = copy.deepcopy(self.config)
                target = config["scoring"] if field in ("protocols", "template_date") else config["models"]["instruct"]
                target[field] = value
                write_json(config, self.config_path)
                self.reject_resume("settings")

    def test_each_retained_row_must_match_the_selection_and_provenance(self):
        self.score(limit=1)
        rows = read_jsonl(self.scores)
        row = rows[-1]
        choices = row["choices"]
        for field, value in (("question_id", "foreign"), ("prompt_protocol", "other"), ("model_key", "other"),
                             ("model_id", "base"), ("model_revision", "a" * 40), ("run_sha256", "0" * 64),
                             ("question", "Changed?"), ("source_index", 99), ("fake", False), ("device", "cpu"),
                             ("dtype", "bf16"), ("prompt_format", "plain"),
                             ("correct_label", "B" if row["correct_label"] == "A" else "A"),
                             ("choices", {"A": choices["B"], "B": choices["A"]})):
            with self.subTest(field=field):
                write_jsonl([*rows[:-1], {**row, field: value}], self.scores)
                self.reject_resume("selection|model|fake|prompt|candidates|unverifiable")
        write_jsonl([*rows, rows[0]], self.scores)
        self.reject_resume("duplicate score")

    def test_missing_or_inconsistent_sidecar_cannot_authorize_existing_rows(self):
        self.score(limit=1)
        metadata = json.loads(self.metadata.read_text())
        metadata["config"]["models"]["base"]["tokenizer_id"] = "different"
        write_json(metadata, self.metadata)
        self.reject_resume("settings")
        self.metadata.unlink()
        self.reject_resume("run_metadata")

    def test_resume_cannot_reuse_metadata_from_a_sibling_score_file(self):
        self.score(limit=1)
        self.scores = self.scores.with_name("second.jsonl")
        self.reject_resume("run_metadata")
        self.scores.write_bytes(self.scores.with_name("scores.jsonl").read_bytes())
        self.reject_resume("another score file")

    def test_interrupted_first_pass_can_resume_at_an_unterminated_record(self):
        with patch.object(scoring, "_fake_label_logprobs", side_effect=[(-1.0, -2.0), InterruptedError]):
            with self.assertRaises(InterruptedError):
                self.score(limit=1)
        prefix = self.scores.read_bytes().rstrip(b"\n")
        self.scores.write_bytes(prefix)
        self.assertEqual(self.score(limit=1, resume=True), 3)
        self.assertTrue(self.scores.read_bytes().startswith(prefix + b"\n"))
        self.assertEqual(len({scoring._score_key(row) for row in read_jsonl(self.scores)}), 4)

    def test_score_rejects_scale_and_invalid_ordinary_configs_before_opening_outputs(self):
        manifest = json.loads((ROOT / "configs/day_scale.json").read_text())
        manifest["dataset"] = self.config["dataset"]
        for config in (manifest, dict(manifest, models=self.config["models"]), dict(self.config, models={}),
                       dict(self.config, models={"base": {}}), dict(self.config, scoring={"protocols": []}),
                       dict(self.config, scoring={"protocols": ["other"]})):
            write_json(config, self.config_path)
            for mode in ([], ["--fake"]):
                with self.subTest(keys=list(config), mode=mode), self.assertRaisesRegex(ValueError, "models|protocols"):
                    main([*self.args, *mode])
                self.assertFalse(self.scores.parent.exists())

    def test_empty_or_duplicate_selection_cannot_overwrite_a_run(self):
        self.score(limit=1)
        before = self.scores.read_bytes(), self.metadata.read_bytes()
        item = read_jsonl(self.dataset)[0]
        for items in ([], [item, dict(item, question="Collision?")]):
            write_jsonl(items, self.dataset)
            with self.assertRaisesRegex(ValueError, "No prepared|duplicate question"):
                self.score()
            self.assertEqual((self.scores.read_bytes(), self.metadata.read_bytes()), before)


if __name__ == "__main__":
    unittest.main()
