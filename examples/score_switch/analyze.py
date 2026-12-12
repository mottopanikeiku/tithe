"""Recompute the score-switch example from the pinned local likelihoods, without inference."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from html import escape
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))

from alignmenttax.cross_family import BOOTSTRAP_CHUNK_SIZE, MODELS, PROTOCOLS
from alignmenttax.reanalysis import match_candidates, matched_arrays, split_manifest
from alignmenttax.reanalysis_report import _start
from alignmenttax.reliability import TASKS, _breakdown
from alignmenttax.scale_analysis import MANIFEST, QUESTION_COUNTS, _load_pair, _pair_config
from alignmenttax.scoring import NATIVE_PROMPT_PROTOCOL
from alignmenttax.uncertainty import categorical_values, risk_coverage

RESULTS = ROOT / "results"
FORMATS = ("plain_label", "plain_text", "chat_label", "chat_text")
METRICS = ("accuracy_gain_pp", "brier_reduction_x100")


def _matched_groups(config: dict, manifest: dict) -> tuple[dict, dict]:
    key = config["experiment"]["pair_id"]
    pair = _pair_config(config, key)
    standard, binary, _ = _load_pair(RESULTS / "day_scale", RESULTS / "cross_family", pair, QUESTION_COUNTS)
    if match_candidates(binary["identities"], standard["identities"]) != manifest:
        raise ValueError(f"{key}: candidate mapping differs from matching.json")
    return binary["groups"], standard["groups"]


def ranking_audit() -> dict:
    """Replay the archived Qwen ranking, then change just the sort key."""
    pair_id = "qwen2_5_7b"
    config = next(p for p in json.loads(MANIFEST.read_text())["pairs"] if p["experiment"]["pair_id"] == pair_id)
    archive = RESULTS / "reanalysis"
    manifest = json.loads((archive / "matching.json").read_text())
    binary, standard = _matched_groups(config, manifest)
    group = NATIVE_PROMPT_PROTOCOL, "instruct"
    logits, targets = matched_arrays(binary[group], standard[group], manifest)["matched_strings"]

    summary = json.loads((archive / "summary.json").read_text())
    saved = summary["pairs"][pair_id]["held_out"]["matched_strings"][NATIVE_PROMPT_PROTOCOL]
    calibration, split = split_manifest([m["question"] for m in manifest["matches"]], seed=summary["seed"])
    if split != json.loads((archive / "splits.json").read_text())["matched"]:
        raise ValueError("Question hashes or assignments differ from the archived matched split")
    test = ~calibration
    scores = logits[test]
    correct = scores.argmax(axis=1) == targets[test]
    margins = np.abs(scores[:, 0] - scores[:, 1])
    report = {"calibration_n": int(calibration.sum()), "test_n": len(scores),
              "distinct_margins": len(np.unique(margins)), "random_aurc": float((~correct).mean())}
    for method, temperature in (("raw", 1.0), ("temperature", saved["fits"]["instruct"]["temperature"])):
        scaled = margins / temperature
        # Deliberately replay the original float64 softmax, including its rounding at 1.
        probability = np.exp(-np.log(1.0 + np.exp(-scaled)))
        values = np.column_stack((correct, probability))
        replay = risk_coverage(values)
        archived = saved["risk_coverage"][f"instruct/{method}"]
        np.testing.assert_allclose([replay["aurc"], report["random_aurc"]],
                                   [archived["aurc"], archived["random_ranking_risk"]], rtol=0, atol=1e-12)
        report[method] = {"temperature": temperature, "rounded_to_one": int((probability == 1).sum()),
                          "archived_aurc": replay["aurc"],
                          "margin_aurc": risk_coverage(values, logits=scores)["aurc"]}
    return report


def load_scores(pairs: list[dict]) -> tuple[dict, np.ndarray, np.ndarray]:
    """Axes: matched question, pair, format, checkpoint, categorical metric."""
    manifest = json.loads((RESULTS / "reanalysis/matching.json").read_text())
    shape = (manifest["matched_n"], len(pairs), len(FORMATS), len(MODELS))
    values = np.empty((*shape, 5))
    tied = np.empty(shape, dtype=bool)
    names = {}
    for j, config in enumerate(pairs):
        key = config["experiment"]["pair_id"]
        binary, standard = _matched_groups(config, manifest)
        names[key] = config["models"]["base"]["model_id"].split("/")[-1]
        for p, protocol in enumerate(PROTOCOLS):
            for m, model in enumerate(MODELS):
                arrays = matched_arrays(binary[protocol, model], standard[protocol, model], manifest)
                for t, task in enumerate(TASKS):
                    logits, targets = arrays[task]
                    values[:, j, 2 * p + t, m] = categorical_values(logits, targets)
                    tied[:, j, 2 * p + t, m] = logits[:, 0] == logits[:, 1]
    if not np.array_equal(values[:, :, :2, 0], values[:, :, 2:, 0]):
        raise ValueError("Chat must leave both base readouts unchanged for the opportunity analysis")
    return names, values, tied


def transitions(correct: np.ndarray) -> np.ndarray:
    # Two bits: base, then instruct. 00 stayed wrong, 01 fixed, 10 broke, 11 stayed right.
    return 2 * correct[..., 0] + correct[..., 1]


def tables(state: np.ndarray) -> dict:
    return {name: np.bincount((4 * state[..., k] + state[..., k + 1]).ravel(), minlength=16).reshape(4, 4).tolist()
            for name, k in (("plain", 0), ("chat", 2))}


def events(state: np.ndarray) -> dict[str, np.ndarray]:
    label, text, chat_label, chat_text = np.moveaxis(state == 1, -1, 0)
    risk = (state[..., 0] < 2) & (state[..., 1] < 2)
    return {
        "label_fixes": label, "text_fixes": text, "both_base_wrong": risk,
        "eligible_label": label & risk, "eligible_text": text & risk,
        "kept_chat_label": label & risk & chat_label, "kept_chat_text": text & risk & chat_text,
        "both_plain": label & text, "all_four": label & text & chat_label & chat_text,
        "broke_all_four": (state == 2).all(axis=-1),
        "persistent_plain_errors": (state[..., :2] == 0).all(axis=-1),
    }


def paired_sums(columns: dict[str, np.ndarray], draws: int, seed: int) -> dict[str, np.ndarray]:
    """Row zero is observed. Reuse one question multiplicity vector across every column."""
    n = len(next(iter(columns.values())))
    flat = [v.reshape(n, -1) for v in columns.values()]
    matrix = np.column_stack(flat)
    totals = np.empty((draws + 1, matrix.shape[1]))
    totals[0] = matrix.sum(axis=0)
    rng = np.random.default_rng(seed)
    for start in range(1, draws + 1, BOOTSTRAP_CHUNK_SIZE):
        size = min(BOOTSTRAP_CHUNK_SIZE, draws + 1 - start)
        indices = rng.integers(n, size=(size, n))
        indices += n * np.arange(size)[:, None]
        counts = np.bincount(indices.ravel(), minlength=size * n).reshape(size, n)
        totals[start:start + size] = counts @ matrix
    cuts = np.cumsum([v.shape[1] for v in flat[:-1]])
    return {k: block.reshape(draws + 1, *columns[k].shape[1:])
            for k, block in zip(columns, np.split(totals, cuts, axis=1))}


def simultaneous(gains: np.ndarray) -> tuple[np.ndarray, float]:
    """A single standardized maximum over pairs, formats and metrics, before taking minima."""
    point, draws = gains[0], gains[1:]
    se = draws.std(axis=0, ddof=1)
    maxima = np.max(np.abs(draws - point) / se, axis=(1, 2, 3))
    critical = float(np.quantile(maxima, 0.95))
    radius = critical * se
    return np.stack((point, point - radius, point + radius), axis=-1), critical


def expected_overlap(labels: np.ndarray, texts: np.ndarray, risk: np.ndarray) -> np.ndarray:
    """Independent placement within each pair. An empty risk set contributes zero."""
    products = np.multiply(labels, texts, dtype=float)
    return np.divide(products, risk, out=products, where=risk > 0).sum(axis=1)


def panel(sums: dict[str, np.ndarray]) -> dict:
    totals = {k: v.sum(axis=1) for k, v in sums.items()}
    label, text, both = (totals[k] for k in ("eligible_label", "eligible_text", "both_plain"))
    expected = expected_overlap(sums["eligible_label"], sums["eligible_text"], sums["both_base_wrong"])
    stats = {
        "both_per_label_fix_pct": 100 * both / totals["label_fixes"],
        "both_per_text_fix_pct": 100 * both / totals["text_fixes"],
        "all_four_per_label_fix_pct": 100 * totals["all_four"] / totals["label_fixes"],
        "independent_overlap_count": expected,
        "excess_per_eligible_label_pp": 100 * (both - expected) / label,
    }
    for readout, eligible in (("label", label), ("text", text)):
        kept = totals[f"kept_chat_{readout}"]
        stats.update({
            f"{readout}_to_chat_pct": 100 * kept / eligible,
            f"{readout}_to_other_plain_pct": 100 * both / eligible,
            f"{readout}_chat_minus_other_pp": 100 * (kept - both) / eligible,
            f"{readout}_to_all_four_pct": 100 * totals["all_four"] / eligible,
        })
        for metric in ("confidence_pp", "nll_nats"):
            key = f"persistent_{readout}_delta_{metric}"
            stats[key] = totals[key] / totals["persistent_plain_errors"]
    return {k: np.round([v[0], *np.quantile(v[1:], (0.025, 0.975))], 4).tolist() for k, v in stats.items()}


def check_marginals(pairs: list[dict], gains: np.ndarray, values: np.ndarray) -> list[tuple]:
    """Rebuild the points from scores; read the paired contrast bounds, not marginal bounds."""
    with (RESULTS / "reanalysis/candidate_control.csv").open(newline="") as source:
        published = {(r["pair_id"], r["protocol"], r["condition"], r["metric"]): r for r in csv.DictReader(source)}
    comparisons = []
    over = total = 0
    for j, config in enumerate(pairs):
        exp = config["experiment"]
        key = exp["pair_id"]
        expected = [[sign * 100 * float(published[key, protocol, task + "/instruct_minus_base", metric]["point"])
                     for metric, sign in (("accuracy", 1), ("brier", -1))]
                    for protocol in PROTOCOLS for task in TASKS]
        np.testing.assert_allclose(gains[j], expected, rtol=0, atol=1e-9, err_msg=key)

        # First two formats are the shared plain prompts, in TASKS order.
        changes = []
        for t, task in enumerate(TASKS):
            base, instruct = (_breakdown(values[:, j, t, m]) for m in range(len(MODELS)))
            change = instruct["ece"] - base["ece"]
            for condition, point in (("base", base["ece"]), ("instruct", instruct["ece"]), ("instruct_minus_base", change)):
                row = published[key, PROTOCOLS[0], f"{task}/{condition}", "ece"]
                np.testing.assert_allclose(point, float(row["point"]), rtol=0, atol=1e-12, err_msg=key)
            changes.append(100 * change)
            if task == "matched_strings":
                for result in (base, instruct):
                    total += len(result["bins"])
                    over += sum(b["gap"] < 0 for b in result["bins"])
        contrast = published[key, PROTOCOLS[0], "labels_minus_strings_delta", "ece"]
        difference = changes[0] - changes[1]
        np.testing.assert_allclose(difference, 100 * float(contrast["point"]), rtol=0, atol=1e-9, err_msg=key)
        name = f'{exp["family"].split()[0]} {exp["parameters_billion"]:g}B'
        comparisons.append((name, *changes, difference, 100 * float(contrast["ci_low"]), 100 * float(contrast["ci_high"])))
    print(f"Plain text: confidence exceeded accuracy in {over}/{total} bins.")
    return comparisons


def calibration_figure(rows: list[tuple], n: int) -> str:
    """Signed changes alongside a forest plot of their within-question contrast."""
    parts = ['''<svg xmlns="http://www.w3.org/2000/svg" width="648" height="600" viewBox="0 0 540 500" role="img" aria-labelledby="title desc">
<title id="title">Change in calibration error</title>
<desc id="desc">Positive changes mean worse calibration. Dots show the A/B change minus the text change. Whiskers are pointwise 95% intervals from paired question resampling.</desc>
<rect width="540" height="500" fill="white"/>
<g font-family="Arial, Helvetica, sans-serif" font-size="21" fill="#162b3b">
<text x="14" y="36" font-size="28" font-weight="bold">Change in calibration error</text>
<text x="14" y="65" fill="#415466">Instruct minus base, in percentage points</text>
<g font-weight="bold">
<text x="14" y="101">Pair</text>
<text x="222" y="101" text-anchor="end">A/B</text>
<text x="291" y="101" text-anchor="end">Text</text>
<text x="415" y="101" text-anchor="middle">A/B − text</text>
</g>
<path d="M384 112V437 M434 112V437 M484 112V437" stroke="#d6e0e6"/>
<path d="M334 112V437" stroke="#536778" stroke-width="1.8"/>
<path d="M14 112H526 M14 437H526" stroke="#8296a6"/>''']
    for i, (name, label, text, difference, low, high) in enumerate(sorted(rows, key=lambda row: -row[3])):
        x, a, b = (334 + 5 * v for v in (difference, low, high))
        interval = f"{difference:+.1f} [{low:+.1f}, {high:+.1f}]".replace("-", "−")
        parts.append(f'<g transform="translate(0 {131 + 36 * i})"><title>{escape(name)}: {interval}</title>')
        parts.append(f'<text x="14" y="7">{escape(name)}</text>')
        for right, value in ((222, label), (291, text)):
            color = "#a53c16" if value > 0 else "#00655e"
            number = f"{value:+.1f}".replace("-", "−")
            parts.append(f'<text x="{right}" y="7" text-anchor="end" fill="{color}">{number}</text>')
        parts.append(f'<path d="M{a:.1f} 0H{b:.1f} M{a:.1f} -5v10 M{b:.1f} -5v10" stroke="#125382" stroke-width="3"/>')
        parts.append(f'<circle cx="{x:.1f}" cy="0" r="6" fill="#125382" stroke="white" stroke-width="1.5"/></g>')
    parts.append(f'''<g font-size="20" fill="#415466">
<g text-anchor="middle">
<text x="334" y="459">0</text>
<text x="384" y="459">+10</text>
<text x="434" y="459">+20</text>
<text x="484" y="459">+30</text>
</g>
<text x="14" y="488">{n} questions</text>
<text x="526" y="488" text-anchor="end">Whiskers: paired 95% intervals</text>
</g></g></svg>
''')
    return "\n".join(parts)


def analyze() -> tuple[dict, str, str]:
    config = json.loads(MANIFEST.read_text())
    pairs = sorted(config["pairs"], key=lambda p: (p["experiment"]["family"], p["experiment"]["parameters_billion"]))
    names, values, tied = load_scores(pairs)
    settings = config["analysis"]
    draws, seed = settings["bootstrap_iterations"], settings["bootstrap_seed"]
    correct = values[..., 0].astype(bool)
    state = transitions(correct)
    flags = events(state)
    delta = values[..., 1, :] - values[..., 0, :]
    gains = np.stack((delta[..., 0], -delta[..., 3]), axis=-1)
    columns = {"gains": gains, **flags}
    missed = flags["persistent_plain_errors"]
    for k, readout in enumerate(("label", "text")):
        columns[f"persistent_{readout}_delta_confidence_pp"] = 100 * delta[:, :, k, 1] * missed
        columns[f"persistent_{readout}_delta_nll_nats"] = delta[:, :, k, 4] * missed
    sums = paired_sums(columns, draws, seed)
    bands, critical = simultaneous(sums.pop("gains") * (100 / len(state)))
    comparisons = check_marginals(pairs, bands[..., 0], values)
    floors = bands.min(axis=1)  # project simultaneous endpoints, not percentiles of bootstrap minima
    result = {
        "questions": len(state), "draws": draws, "seed": seed, "max_critical": round(critical, 6),
        "interval_order": ["estimate", "low_95", "high_95"],
        "table_axes": "rows label, columns text; both ordered WW, WR, RW, RR (base then instruct)",
        "tables": tables(state), "counts": {k: int(v.sum()) for k, v in flags.items()},
        "pointwise": panel(sums),
        "exact_ties_by_format_base_instruct": dict(zip(FORMATS, tied.sum(axis=(0, 1)).tolist())),
        "counts_if_ties_choose_B": {k: int(v.sum()) for k, v in events(transitions(correct ^ tied)).items()},
        "pairs": {},
    }
    for j, key in enumerate(names):
        rows = np.concatenate((bands[j], floors[j, None])).round(4)
        result["pairs"][key] = {
            "tables": tables(state[:, j]), "counts": {k: int(v[:, j].sum()) for k, v in flags.items()},
            "simultaneous": {fmt: dict(zip(METRICS, row.tolist())) for fmt, row in zip((*FORMATS, "floor"), rows)},
        }
    return result, figure(names, floors), calibration_figure(comparisons, len(state))


def figure(names: dict, floors: np.ndarray) -> str:
    bottom = 93 + 36 * len(names)
    parts = _start(1090, bottom + 44, "Smallest instruct gain across the four formats",
                   "Dots show each pair's worst format for each metric, with simultaneous 95% bands. "
                   "A lower endpoint above zero means every format improved on that metric.")
    parts.append('<text x="20" y="48" fill="#455566">Positive favors instruct. Whiskers: simultaneous 95% bands. '
                 'Blue clears zero; orange falls below; gray spans zero.</text>')
    for j, name in enumerate(names.values()):
        y = 110 + 36 * j
        if j % 2 == 0:
            parts.append(f'<rect x="12" y="{y-17}" width="1066" height="34" fill="#f3f6f8"/>')
        parts.append(f'<text x="20" y="{y+4}" font-size="13">{escape(name)}</text>')
    for k, (left, heading) in enumerate(((186, "Accuracy change · percentage points"), (638, "Brier reduction · ×100"))):
        rows = floors[:, k]
        low = 5 * np.floor(rows[:, 1].min() / 5)
        high = 5 * np.ceil(rows[:, 2].max() / 5)
        scale = 258 / (high - low)
        parts.append(f'<text x="{left}" y="78" font-weight="bold" font-size="14">{heading}</text>')
        parts.append(f'<text x="{left+274}" y="78" fill="#455566">Minimum [95% band]</text>')
        for tick in range(int(low // 10) * 10, int(high) + 1, 10):
            if tick >= low:
                x = left + (tick - low) * scale
                line = "#526576" if tick == 0 else "#d5dfe6"
                parts.append(f'<path d="M{x:.1f} 92 V{bottom}" stroke="{line}"/>')
                parts.append(f'<text x="{x:.1f}" y="{bottom+21}" text-anchor="middle">{tick}</text>')
        for j, (point, lo, hi) in enumerate(rows):
            x, a, b = left + (rows[j] - low) * scale
            y = 110 + 36 * j
            color = "#17649b" if lo > 0 else "#a44512" if hi < 0 else "#526576"
            parts.append(f'<path d="M{a:.1f} {y} H{b:.1f} M{a:.1f} {y-4}v8 M{b:.1f} {y-4}v8" '
                         f'stroke="{color}" stroke-width="1.8"/>')
            parts.append(f'<circle cx="{x:.1f}" cy="{y}" r="4.6" fill="{color}"/>')
            parts.append(f'<text x="{left+274}" y="{y+4}" fill="{color}" font-size="13" '
                         f'font-variant-numeric="tabular-nums">{point:+.1f} [{lo:+.1f}, {hi:+.1f}]</text>')
    return "\n".join([*parts, "</g></svg>", ""])


def _artifacts(result: dict, floors: str, calibration: str) -> dict[str, bytes]:
    return {"results.json": (json.dumps(result, indent=2, allow_nan=False) + "\n").encode(),
            "floors.svg": floors.encode(), "calibration.svg": calibration.encode()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--write", action="store_true", help="replace this example's JSON and figures instead of checking them")
    mode.add_argument("--audit", action="store_true", help="audit the held-out Qwen2.5-7B native text ranking only")
    args = parser.parse_args()
    if args.audit:
        report = ranking_audit()
        print(f"Qwen2.5-7B Instruct, native matched text: {report['calibration_n']} calibration, "
              f"{report['test_n']} held out, {report['distinct_margins']} distinct margins.")
        print(f"AURC (lower is better); expected random order: {report['random_aurc']:.6f}")
        for method in ("raw", "temperature"):
            row = report[method]
            print(f"{method} (T={row['temperature']:.6g}): {row['rounded_to_one']} rounded to 1; "
                  f"archived {row['archived_aurc']:.6f}, margin {row['margin_aurc']:.6f}")
        return
    result, floors, calibration = analyze()
    for filename, content in _artifacts(result, floors, calibration).items():
        path = HERE / filename
        if args.write:
            path.write_bytes(content)
        elif path.read_bytes() != content:
            raise SystemExit(f"Recomputed {filename} differs from the saved example")
    counts = result["counts"]
    print(f"{len(result['pairs'])} pairs × {result['questions']} questions; matched accuracy and Brier gains and plain ECE. "
          f"Of {counts['eligible_label']} A/B fixes where base also missed text, {counts['both_plain']} fixed text and "
          f"{counts['all_four']} held in all four formats. {'Wrote' if args.write else 'Verified'} JSON and both figures.")


if __name__ == "__main__":
    main()
