# Did the same mistakes get fixed?

**91 of 465** A/B fixes were also text fixes (19.6%, paired 95% interval 15.5–23.7%). That is a small share, but **more overlap than the two fix rates alone would predict**.

A fix means base was wrong and instruct was right. The [two tests](../../README.md) cover 779 questions and nine checkpoint pairs, so counts refer to 7,011 pair–question observations. Of 751 plain A/B fixes, **286 were already right on text** at base. Exclude those from the denominator: only the 1,808 cases where base missed both tests offer a chance to fix both.

| Among those double misses | Plain A/B fixes | Plain text fixes |
|---|---:|---:|
| Starting count | 465 | 226 |
| Also fixed in the other plain test | 91 (19.6%) | 91 (40.3%) |
| Still fixed with the native prompt | 357 (76.8%) | 175 (77.4%) |
| Fixed in all four formats | 67 | 67 |

**A reference for overlap.** Within each pair, independently placing `L` A/B fixes and `T` text fixes among its `N` double misses predicts `L × T / N` shared fixes. Summed across pairs that gives 64.3, versus 91 observed. The excess is 5.7 percentage points [2.8, 8.6] of eligible A/B fixes. This accounts for pair mix, not question difficulty. It is a descriptive comparison, not a randomization test.

**What changed?** The native prompt uses the instruct chat template and also changes the A/B instruction. The base decisions stay fixed. Switching from A/B to text changes demonstrations, option visibility and continuation length together. The retention rates condition on different sets of fixes and do not isolate a causal effect. Breaking exact score ties toward B rather than A gives 96 shared fixes out of 482 eligible A/B fixes.

## Can an aggregate gain survive all four formats?

[Worst-format gains and simultaneous bands](floors.svg) show the minimum change across plain and native prompts for A/B and text. Only Mistral 7B and Qwen2.5 7B and 32B have a lower bound above zero for accuracy in every format. None does for Brier reduction. Positive means better: instruct minus base for accuracy, base minus instruct for categorical Brier. Brier measures probability quality, not calibration alone.

For both analyses, resample questions 10,000 times (PCG64, seed 20260420), carrying all pairs and formats together. Pool counts, not rates, and recompute denominators and the overlap reference each time. The intervals above are pointwise percentiles. The nine pairs are fixed; topic dependence and training variation are not modeled.

For the minima, first form approximate simultaneous 95% bands over all 72 gains (9 pairs × 4 formats × 2 metrics). In each draw take the largest absolute deviation from the observed gain divided by its bootstrap standard deviation across draws. The 95th percentile of these maxima is 3.314. Add and subtract that many standard deviations for each gain, then minimize the lower and upper endpoints separately. This avoids selecting the worst format and quoting its marginal interval.

## Why the Qwen ranking changed

**With two choices, temperature scaling cannot change the confidence ranking.** For Qwen2.5-7B Instruct on native-prompt matched text, the [archived figure](../../results/reanalysis/risk_coverage_matched_strings_native.svg) suggests otherwise. Run this read-only check from the checkout root:

```sh
python -B examples/score_switch/analyze.py --audit
```

The audit uses the [same split](../../docs/method.md#held-out-calibration-and-ranking) as the archive: 398 questions to fit the temperature, **381 held out** to compare both rankings. Keep the most confident prediction, then the top two, and so on through all 381. Average the error rates of these prefixes to get the area under the risk–coverage curve (AURC). Lower is better. Random order has expected AURC **0.485564**, the model’s error rate.

| Ranking key | Raw AURC | Scaled AURC |
|---|---:|---:|
| [Archived winning probability](../../results/reanalysis/summary.json#L40394-L40401) | 0.473308 | 0.488861 |
| Absolute log-likelihood margin | **0.488861** | **0.488861** |

All 381 margins differ, but 27 raw winning probabilities round to exactly 1. The archive averaged over possible orders within that artificial tie, making the raw ranking look better than random. Dividing the margins by the [fitted temperature](../../results/reanalysis/temperatures.csv#L97) separates the rounded probabilities without changing the true order. Both margin rankings are slightly worse than random on this sample. The audit replays the archived calculation and changes only the ranking key; it does not refit, resample or replace the archived results.

**With more than two choices, scaling can change the order.** On [native MC1](../../results/reanalysis/risk_coverage_mc1_native.svg), 39 of Qwen2.5-14B Instruct’s 398 held-out predictions round to confidence 1. Rank by the winner’s log odds against **all** other answers instead: subtract the winning log likelihood from each rival’s, divide by the temperature, then take the negative log-sum-exp. Raw AURC changes from **0.259655 to 0.251620**. All 20 most confident predictions are correct. Scaled AURC stays **0.288124**.

To regenerate the corrected curves and tables from the checkout root:

```sh
PYTHONPATH=src python -B -m alignmenttax.reanalysis
```

Find the curves in `reports/reanalysis/diagnostics.json`, held-out AURCs in `reports/reanalysis/summary.json` and the full-task report in `reports/day_scale/`. Keep `results/reanalysis/` and `results/day_scale/analysis/` as historical evidence. Writing there requires `--overwrite-archive`; replacing the original rankings would invalidate `--audit`.

## Reproduce offline

From the repository root with Python 3.10+ and NumPy 2.x:

```sh
python -B examples/score_switch/analyze.py
python -B -m unittest discover -s tests -p test_score_switch.py
```

The script reads the [saved scores](../../results/NOTICE.txt), rechecks the [mapping](../../results/reanalysis/matching.json), and compares all 72 gains and the plain ECE estimates with [the archive](../../results/reanalysis/candidate_control.csv). It checks [results.json](results.json) and both SVGs byte for byte. The [main figure](calibration.svg) takes its paired interval endpoints from the archive; the [single-pair command](../../README.md#check-the-result-locally) recomputes them from likelihoods. `--write` replaces only this example’s JSON and figures.
