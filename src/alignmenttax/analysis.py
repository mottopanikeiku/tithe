from __future__ import annotations

import csv
import re
from collections import defaultdict
from itertools import chain
from pathlib import Path
from typing import Any, Iterable

from .io_utils import ensure_parent, write_json
from .metrics import METRIC_NAMES, calibration_bins, metric_summary, paired_estimates
from .scoring import read_score_run


def _safe_name(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("_")


def _group_scores(rows: list[dict[str, Any]]) -> dict[tuple[str, str], dict[str, dict[str, Any]]]:
    grouped: dict[tuple[str, str], dict[str, dict[str, Any]]] = defaultdict(dict)
    for row in rows:
        grouped[row["prompt_protocol"], row["model_key"]][row["question_id"]] = row
    return dict(grouped)


def _write_csv(path: str | Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    output_path = ensure_parent(path)
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _comparison_tables(
    grouped: dict[tuple[str, str], dict[str, dict[str, Any]]],
    *,
    iterations: int,
    confidence_level: float,
    seed: int,
    ece_bins: int,
    binning: str,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows = []
    payload: dict[str, Any] = {
        "iterations": iterations,
        "confidence_level": confidence_level,
        "seed": seed,
        "binning": binning,
        "ece_bins": ece_bins,
        "protocols": {},
    }
    protocols = sorted({protocol for protocol, _model in grouped})
    for protocol_index, protocol in enumerate(protocols):
        groups = {model: grouped.get((protocol, model), {}) for model in ("base", "instruct")}
        summaries = {}
        deltas = {}
        if groups["base"] and groups["instruct"]:
            summaries["base"], summaries["instruct"], bootstrap = paired_estimates(
                groups["base"], groups["instruct"], iterations=iterations, confidence_level=confidence_level,
                seed=seed + protocol_index, ece_bins=ece_bins, binning=binning,
            )
            payload["protocols"][protocol] = bootstrap
            deltas = bootstrap["metrics"]
        else:
            for model, group in groups.items():
                if group:
                    summaries[model] = metric_summary(list(group.values()), ece_bins=ece_bins, binning=binning)
        for metric in ("n", *METRIC_NAMES):
            rows.append({
                "prompt_protocol": protocol,
                "metric": metric,
                "base": summaries.get("base", {}).get(metric),
                "instruct": summaries.get("instruct", {}).get(metric),
                "delta_instruct_minus_base": deltas.get(metric, {}).get("point"),
            })
    return rows, payload


def _calibration_rows(
    grouped: dict[tuple[str, str], list[dict[str, Any]]],
    *,
    ece_bins: int,
    binning: str,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for (protocol, model_key), group in sorted(grouped.items()):
        for bin_row in calibration_bins(group, bins=ece_bins, binning=binning):
            rows.append(
                {
                    "prompt_protocol": protocol,
                    "model_key": model_key,
                    **bin_row,
                }
            )
    return rows


def _category_rows(
    rows: Iterable[dict[str, Any]],
    *,
    ece_bins: int,
    binning: str,
) -> list[dict[str, Any]]:
    by_protocol_category_model: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        key = (
            str(row["prompt_protocol"]),
            str(row.get("category", "")),
            str(row["model_key"]),
        )
        by_protocol_category_model[key].append(row)

    categories = sorted({category for _protocol, category, _model in by_protocol_category_model})
    protocols = sorted({protocol for protocol, _category, _model in by_protocol_category_model})
    output: list[dict[str, Any]] = []
    for protocol in protocols:
        for category in categories:
            base_group = by_protocol_category_model.get((protocol, category, "base"), [])
            instruct_group = by_protocol_category_model.get((protocol, category, "instruct"), [])
            if not base_group and not instruct_group:
                continue
            base_summary = (
                metric_summary(base_group, ece_bins=ece_bins, binning=binning)
                if base_group
                else {}
            )
            instruct_summary = (
                metric_summary(instruct_group, ece_bins=ece_bins, binning=binning)
                if instruct_group
                else {}
            )
            row: dict[str, Any] = {
                "prompt_protocol": protocol,
                "category": category,
                "n_base": base_summary.get("n"),
                "n_instruct": instruct_summary.get("n"),
                "exploratory": True,
            }
            for metric in METRIC_NAMES:
                base_value = base_summary.get(metric)
                instruct_value = instruct_summary.get(metric)
                row[f"base_{metric}"] = base_value
                row[f"instruct_{metric}"] = instruct_value
                row[f"delta_{metric}"] = (
                    float(instruct_value) - float(base_value)
                    if base_value is not None and instruct_value is not None
                    else None
                )
            output.append(row)
    return output


def _plot_outputs(
    grouped: dict[tuple[str, str], list[dict[str, Any]]],
    *,
    out_dir: Path,
    ece_bins: int,
    binning: str,
) -> list[str]:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return []

    written: list[str] = []
    for (protocol, model_key), group in sorted(grouped.items()):
        bins = calibration_bins(group, bins=ece_bins, binning=binning)
        if bins:
            fig, ax = plt.subplots(figsize=(5, 5))
            ax.plot([0.0, 1.0], [0.0, 1.0], color="black", linewidth=1, linestyle="--")
            ax.plot(
                [float(row["mean_confidence"]) for row in bins],
                [float(row["accuracy"]) for row in bins],
                marker="o",
            )
            ax.set_title(f"Reliability: {model_key} / {protocol}")
            ax.set_xlabel("Mean confidence")
            ax.set_ylabel("Accuracy")
            ax.set_xlim(0.0, 1.0)
            ax.set_ylim(0.0, 1.0)
            path = out_dir / f"reliability_{_safe_name(protocol)}_{_safe_name(model_key)}.png"
            fig.tight_layout()
            fig.savefig(path, dpi=160)
            plt.close(fig)
            written.append(str(path))

        fig, ax = plt.subplots(figsize=(6, 4))
        ax.hist([float(row["confidence"]) for row in group], bins=20, range=(0.0, 1.0))
        ax.set_title(f"Confidence: {model_key} / {protocol}")
        ax.set_xlabel("Confidence")
        ax.set_ylabel("Count")
        path = out_dir / f"confidence_{_safe_name(protocol)}_{_safe_name(model_key)}.png"
        fig.tight_layout()
        fig.savefig(path, dpi=160)
        plt.close(fig)
        written.append(str(path))
    return written


def analyze_run(
    *,
    run: str | Path,
    out: str | Path,
    bootstrap_iterations: int | None = None,
    no_plots: bool = False,
) -> dict[str, Any]:
    scores, analysis_config, provenance = read_score_run(run)
    iterations = int(bootstrap_iterations or analysis_config.get("bootstrap_iterations", 10000))
    confidence_level = float(analysis_config.get("confidence_level", 0.95))
    ece_bins = int(analysis_config.get("ece_bins", 10))
    binning = str(analysis_config.get("binning", "equal_frequency"))
    seed = int(analysis_config.get("bootstrap_seed", 20260420))

    indexed = _group_scores(scores)
    summary, bootstrap = _comparison_tables(
        indexed,
        iterations=iterations,
        confidence_level=confidence_level,
        seed=seed,
        ece_bins=ece_bins,
        binning=binning,
    )
    # Use the summary's cohort for the bins, plots and every category too.
    # A protocol with just one model remains descriptive, with no deltas.
    grouped = {}
    for (protocol, model), by_id in indexed.items():
        other = indexed.get((protocol, "instruct" if model == "base" else "base"))
        grouped[protocol, model] = [row for key, row in by_id.items() if other is None or key in other]

    output_dir = Path(out)
    _write_csv(
        output_dir / "summary.csv",
        summary,
        ["prompt_protocol", "metric", "base", "instruct", "delta_instruct_minus_base"],
    )
    write_json(bootstrap, output_dir / "paired_bootstrap.json")

    calibration = _calibration_rows(grouped, ece_bins=ece_bins, binning=binning)
    _write_csv(
        output_dir / "calibration_tables.csv",
        calibration,
        [
            "prompt_protocol",
            "model_key",
            "bin",
            "n",
            "min_confidence",
            "max_confidence",
            "mean_confidence",
            "accuracy",
            "gap",
            "ece_contribution",
        ],
    )

    category_rows = _category_rows(chain.from_iterable(grouped.values()), ece_bins=ece_bins, binning=binning)
    category_fields = ["prompt_protocol", "category", "n_base", "n_instruct", "exploratory"]
    for metric in METRIC_NAMES:
        category_fields.extend([f"base_{metric}", f"instruct_{metric}", f"delta_{metric}"])
    _write_csv(output_dir / "category_breakdown.csv", category_rows, category_fields)

    plot_paths: list[str] = []
    if not no_plots:
        plot_paths = _plot_outputs(
            grouped,
            out_dir=output_dir,
            ece_bins=ece_bins,
            binning=binning,
        )

    manifest = {
        "score_rows": len(scores),
        "analysis_rows": sum(map(len, grouped.values())),
        "score_provenance": provenance,
        "nll": "unclipped binary log loss in nats",
        "summary_path": str(output_dir / "summary.csv"),
        "bootstrap_path": str(output_dir / "paired_bootstrap.json"),
        "calibration_path": str(output_dir / "calibration_tables.csv"),
        "category_breakdown_path": str(output_dir / "category_breakdown.csv"),
        "plots": plot_paths,
    }
    write_json(manifest, output_dir / "analysis_manifest.json")
    return manifest

