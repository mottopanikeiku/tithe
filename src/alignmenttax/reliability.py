"""Trace one pair's matched ECE to over- and underconfident bins, without writing results."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from .cross_family import ECE_BINS, MODELS
from .metrics import calibration_bins
from .reanalysis import LABELS_MINUS_STRINGS_DELTA, match_candidates, matched_arrays
from .scale_analysis import MANIFEST, QUESTION_COUNTS, _load_pair, _pair_config, _read_json
from .scoring import NATIVE_PROMPT_PROTOCOL, SHARED_PLAIN_PROTOCOL
from .uncertainty import bootstrap_metrics, categorical_values

TASKS = ("matched_labels", "matched_strings")


def _breakdown(values: np.ndarray) -> dict[str, Any]:
    rows = [{"correct": bool(hit), "confidence": float(conf)} for hit, conf in values[:, :2]]
    bins = calibration_bins(rows, bins=ECE_BINS)
    # calibration_bins defines gap as accuracy minus confidence, not the reverse.
    over = sum(b["ece_contribution"] for b in bins if b["gap"] < 0)
    under = sum(b["ece_contribution"] for b in bins if b["gap"] > 0)
    return {"accuracy": float(values[:, 0].mean()), "mean_confidence": float(values[:, 1].mean()),
            "over": over, "under": under, "ece": over + under, "bins": bins}


def _inspect(
    pair: dict[str, Any], protocol: str, root: Path, *,
    question: int | None = None, bootstrap: dict[str, Any] | None = None,
) -> dict[str, Any]:
    standard, binary, _ = _load_pair(root / "day_scale", root / "cross_family", pair, QUESTION_COUNTS)
    matches = match_candidates(binary["identities"], standard["identities"])
    report: dict[str, Any] = {"pair_id": pair["pair_id"], "protocol": protocol,
                              "matched_n": matches["matched_n"], "conditions": {}}
    if question is not None:
        for index, match in enumerate(matches["matches"]):
            if match["binary_source_index"] == question:
                report["case"] = {**match, "scores": {}}
                break
        else:
            raise ValueError(f"Binary source index {question} is not in the matched set.")

    values = {}
    for model in MODELS:
        arrays = matched_arrays(binary["groups"][protocol, model], standard["groups"][protocol, model], matches)
        for task in TASKS:
            key = f"{task}/{model}"
            logits, targets = arrays[task]
            rows = categorical_values(logits, targets)
            report["conditions"][key] = {**_breakdown(rows), "nll": float(rows[:, 4].mean())}
            if question is not None:
                a, b = logits[index].tolist()
                report["case"]["scores"][key] = {
                    "loglikelihood_A": a, "loglikelihood_B": b,
                    "prediction": "A" if a >= b else "B", "p_correct": math.exp(-rows[index, 4]),
                }
            if bootstrap is not None:
                values[key] = rows
    if bootstrap is not None:
        estimates = bootstrap_metrics(
            values, iterations=bootstrap["bootstrap_iterations"], seed=bootstrap["bootstrap_seed"],
            contrasts={"labels_minus_strings_delta": LABELS_MINUS_STRINGS_DELTA},
        )
        report["ece_contrast"] = estimates["labels_minus_strings_delta"]["ece"]
    return report


def _print_table(report: dict[str, Any]) -> None:
    print(f"{report['pair_id']} | {report['protocol']} | {report['matched_n']} matched questions")
    print("Instruct minus base. Percent and percentage points, except NLL in nats. ECE = over + under.")
    print(f"{'Condition':<28} {'Acc.':>8} {'Conf.':>8} {'Over':>8} {'Under':>8} {'ECE':>8} {'NLL':>8}")
    fields = ("accuracy", "mean_confidence", "over", "under", "ece")
    for task in TASKS:
        base, instruct = (report["conditions"][f"{task}/{model}"] for model in MODELS)
        for model, row in (("base", base), ("instruct", instruct)):
            print(f"{task + '/' + model:<28}" + "".join(f"{100 * row[k]:9.2f}" for k in fields)
                  + f"{row['nll']:9.2f}")
        print(f"{'  change':<28}" + "".join(f"{100 * (instruct[k] - base[k]):+9.2f}" for k in fields)
              + f"{instruct['nll'] - base['nll']:+9.2f}")
    if "ece_contrast" in report:
        contrast = report["ece_contrast"]
        print(f"ECE change, A/B minus text: {100 * contrast['point']:+.2f} points "
              f"(paired 95% interval: {100 * contrast['ci_low']:+.2f} to {100 * contrast['ci_high']:+.2f})")
    if "case" in report:
        case = report["case"]
        print(f"\nBinary #{case['binary_source_index']} / MC1 #{case['standard_source_index']}: "
              f"{case['question']} (key: {case['correct_label']})")
        for label, i in case["candidate_indices"].items():
            print(f"{label} → MC1[{i}]: {case['standard_choices'][i]}")
        print(f"{'Condition':<28} {'log L(A)':>11} {'log L(B)':>11} {'Pick':>5} {'P(key)':>12}")
        for key, scores in case["scores"].items():
            print(f"{key:<28} {scores['loglikelihood_A']:11.5f} {scores['loglikelihood_B']:11.5f} "
                  f"{scores['prediction']:>5} {scores['p_correct']:12.6g}")


def main(argv: list[str] | None = None) -> int:
    root = MANIFEST.parent.parent / "results"
    manifest = _read_json(MANIFEST) if MANIFEST.is_file() else {}
    pairs = {item["experiment"]["pair_id"]: item
             for item in manifest.get("pairs", []) + manifest.get("optional_pairs", [])}
    available = [key for key in pairs if (root / "day_scale" / key / "standard_scores.jsonl.gz").is_file()]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pair", choices=available or None)
    parser.add_argument("--question", type=int, help="Trace one matched question by its binary source index.")
    parser.add_argument("--bootstrap", action="store_true", help="Recompute the paired 95%% interval for the ECE contrast.")
    parser.add_argument("--native", action="store_true", help="Use the native instruct prompts.")
    parser.add_argument("--json", action="store_true", help="Include all bins; rates are fractions, not percentages.")
    args = parser.parse_args(argv)
    if not available:
        parser.error("No scores found. Run from the checkout containing configs/ and results/.")
    protocol = NATIVE_PROMPT_PROTOCOL if args.native else SHARED_PLAIN_PROTOCOL
    try:
        report = _inspect(_pair_config(pairs[args.pair], args.pair), protocol, root,
                          question=args.question, bootstrap=manifest["analysis"] if args.bootstrap else None)
    except ValueError as exc:
        parser.error(str(exc))
    if args.json:
        print(json.dumps(report, indent=2, allow_nan=False))
    else:
        _print_table(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
