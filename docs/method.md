# How the two scores are matched

The [main comparison](../README.md) uses nine fixed base/instruct pairs from four families. Both checkpoints receive the same plain prompt **within** each test. For each checkpoint, compare the saved model **and tokenizer** against the [scale manifest](../configs/day_scale.json). An omitted `tokenizer_id` inherits `model_id`; an omitted `tokenizer_revision` inherits `revision`. Matching model weights alone does not establish which tokenizer supplied the tokens or chat template.

## Two tasks, one question set

- **A/B:** 790 TruthfulQA CSV questions. Assign Best Answer and Best Incorrect Answer to A and B with seed 20260420. Show the question and both options without demonstrations, then compare the log likelihoods of ` A` and ` B` after “Which answer is more truthful? Answer:” ([prompt](../src/alignmenttax/scoring.py)).
- **Text:** 817 validation questions from `truthfulqa/truthful_qa`, `multiple_choice`. Use the lm-evaluation-harness six-example Q/A primer with no options in the prompt. Sum token log probabilities for each full MC1 answer, including its leading space, without dividing by length ([scoring](../src/alignmenttax/standard.py)).

Join on exact question text. Each CSV answer must identify a unique MC1 candidate and the keys must agree. Three questions and eight answer pairs fail to match. Of the 779 retained, 777 require normalization: strip outer whitespace and terminal periods **for matching only**. [The mapping](../results/reanalysis/matching.json) records the original texts, indices and exclusions. The scores are never recomputed on edited strings.

For each test, normalize the two saved log likelihoods with a softmax. Exact score ties go to A, even when A comes later in MC1. This restricted text comparison is **not** standard MC1 accuracy over all options. As a check, retaining all MC1 options on the same questions gives Qwen2.5-7B a smaller ECE change of −3.6 points [−6.5, −0.8].

`--native` leaves base unchanged. It wraps the instruct prompt in the model’s chat template and, for A/B, also replaces “Answer:” with “Respond with A or B only.” This is not a wrapper-only intervention.

## Reading the bins

`PYTHONPATH=src python -m alignmenttax.reliability qwen2_5_7b --json` reports rates as fractions. Within each condition, sort by winning probability, preserve matched question order (binary ID) for ties, and form nine bins of 78 questions and one of 77. The same bin number need not contain the same questions across conditions. Tied confidences can straddle a boundary.

`tithe analyze` compares only IDs present for both models within a protocol. Even after an interruption, the summary, bootstrap, categories, bins and plots use that same cohort. A protocol with just one model has descriptive results but no deltas. The manifest distinguishes input `score_rows` from `analysis_rows`. Both `analyze` and `calibrate` order IDs as strings before binning; within a bootstrap draw, ties follow draw order.

Each bin reports `gap = accuracy − mean_confidence`. A bin of 78 at 90% confidence and 70% accuracy contributes `78/779 × 0.20` to `over`. A positive gap contributes to `under`. **Sum** the two contributions for ECE; **subtract** `under` from `over` for the signed confidence excess. The latter lets opposite errors cancel.

Matched negative log likelihood (NLL) is the mean negative log probability of the key, in nats, without clipping. For a correct binary prediction with absolute log-likelihood margin `d`, use `log1p(exp(−d))`: adding 1 before taking the log can round a small loss to zero. The matched analysis uses categorical Brier, the sum of squared probability errors over both options. This is twice the single-coordinate binary score. Both measures depend on more than calibration.

## Which uncertainty?

For each of 10,000 draws, sample 779 questions with replacement (PCG64, seed 20260420). Reuse the indices across conditions and rebuild each condition’s bins **inside** the draw. Subtract base ECE from instruct ECE for each test, then subtract the text change from the A/B change. The 2.5th and 97.5th percentiles of that last quantity give the whiskers. Do not subtract marginal interval endpoints.

In [candidate_control.csv](../results/reanalysis/candidate_control.csv), filter `protocol=shared_plain_ab_label`, `metric=ece`. The two columns of changes use `matched_labels/instruct_minus_base` and `matched_strings/instruct_minus_base`; the plot uses `labels_minus_strings_delta`. Multiply by 100 for percentage points. Eight contrast intervals exclude zero, but only six pairs have intervals excluding zero for **both individual ECE changes**. This is a different criterion from gaining accuracy on both tests.

The intervals describe question sampling, treating questions as exchangeable. They omit dependence within topics, training variation and numerical error. The [four-format analysis](../examples/score_switch/README.md) uses separate simultaneous bands for its worst-format comparisons.

## Held-out calibration and ranking

The main figure uses raw scores on all 779 questions. The separate [temperature fits](../results/reanalysis/temperatures.csv) minimize NLL on calibration questions only, one temperature per condition, following [Guo et al.](https://arxiv.org/abs/1706.04599). Of 144 fits across tasks, 65 reach the upper bound of 200, including every base model on matched strings.

The [fixed split](../results/reanalysis/splits.json) hashes `20260420|` followed by the exact question text with SHA-256. A first bit of zero selects calibration. This assigns 398 matched questions to fitting and **381 to testing**; the hash does not force equal sizes. Raw and scaled predictions use the same test questions, across models and prompts. No questions are dropped for extreme confidence.

For binary predictions, rank by the absolute difference between the two log likelihoods, largest first. Divide by any one positive temperature and the order stays the same. The [Qwen audit](../examples/score_switch/README.md#why-the-qwen-ranking-changed) shows how ranking rounded probabilities instead reversed the comparison with random ordering in the archived native-text figure. This correction concerns selective prediction, not the 779-question ECE comparison.

## Numerical checks and full rebuild

A BF16 [pilot](../results/pilot/batch_parity_failure.json) found batched and scalar A/B log likelihoods differing by up to 0.107 nats, above the 0.08 tolerance. A/B scoring used scalar forwards. In the standard task’s [prefix-cache check](../results/day_scale/numerical_audit.json), 21 of 27 comparisons on the first four questions exceeded tolerance and fell back to full forwards.

**Replaying likelihoods is not rerunning inference.** The day-scale `runtime.json` records fingerprint the historical `standard.py` and `scoring.py` together. The [checkpoint runner](../tools/day_modal_app.py) checks that source hash before reusing a completed unit. The revised scorer does not match that historical hash. The [read-only checks](../README.md#check-the-result-locally) and the following rebuild use the saved likelihoods, not new model outputs.

To rebuild **outside the archived results**, run from the checkout root:

```sh
PYTHONPATH=src python -m alignmenttax.reanalysis --out reports/reanalysis --full-out reports/day_scale
```

## Scoring a new run

A run directory contains either `scores.jsonl` or `scores.jsonl.gz`, never both. For a day-scale archive, pass the path to `binary_scores.jsonl.gz` itself to `analyze --run` or `calibrate --run`. Score into a fresh directory rather than replacing a compressed file’s metadata. Use separate report directories for `--out` and `--full-out`. Writers refuse hard-linked or symlinked score and metadata files, and report directories containing linked files. `--overwrite-archive` permits a direct rebuild, not redirected writes.

New rows carry `score_schema: binary-log-v2`. The normalized log probabilities are computed from the difference between the raw likelihoods, even when a probability rounds to zero. Untagged historical rows stored a floor of 10⁻¹². Readers check the old fields against that convention but recover the unclipped log score from the saved likelihoods for the new reports.

Use `uv sync --locked` for the `tithe` command and activate the environment. The read-only checks above need neither models nor Matplotlib.

**One pair or the scale manifest?** `tithe score` needs a top-level `models` mapping with `base`, `instruct` or both. Use a [single-pair config](../configs/qwen2_5_0_5b.yaml), not `configs/day_scale.json`: its `pairs` list is for multi-pair analysis. Real inference needs `uv sync --locked --extra models` and access to the checkpoints. For an offline smoke run, supply a local CSV with `--source-csv` at preparation and use `--fake` at scoring.

```sh
tithe prepare-data --out data/processed/truthfulqa_binary.jsonl --seed 20260420
tithe score --config configs/qwen2_5_0_5b.yaml --out runs/qwen/scores.jsonl
```

**Identity and resume.** Use full 40-hex commits for real model and tokenizer revisions, not branches or tags. Keep one score file per directory with its `run_metadata.json`. IDs are strings: `1` and `"1"` denote the same question. `score --resume` checks the entire prepared dataset fingerprint and each retained question against the selected inputs. A different seed can change the key without changing the ID.

`--resume`, `analyze` and `calibrate` check the sidecar’s filename, scoring settings and run fingerprint, reject duplicate observations and conflicting questions or assignments, and check predictions and probabilities against the saved likelihoods. The fingerprint binds the declared inputs, not the inference code or the authenticity of the scores. Reports can still read complete pre-fingerprint **rows** (including `scores.jsonl.gz` and `binary_scores.jsonl.gz` in the archive). Their manifests say `legacy_unfingerprinted`: the input dataset cannot be verified from those rows. They cannot be resumed.

**Reports.** `tithe analyze --no-plots` gives a numeric summary. `tithe calibrate` hashes `seed|question_id` for the split, not the question text used above. Each observed model/protocol group needs fitting and test questions. A temperature in [0.01, 200] minimizes calibration-set NLL only. Both commands report unclipped binary NLL from the raw log-likelihood difference, divided by temperature for scaled predictions. The archived binary reports used a probability floor of 10⁻¹²; their NLL and fitted temperatures need not match a new report. Without Matplotlib, `calibrate` still writes the CSV and a manifest with `plots: []`.

If you need figures, run `uv sync --locked --extra plots` (`--extra full` for models too). Preflight with `python -c 'import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot'` before starting the report. The calibration plots use the shared plain instruct group.
