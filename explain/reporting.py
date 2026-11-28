from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd


METRIC_KEYS = (
    "Fid+",
    "Fid-",
    "AUFSC+",
    "AUFSC-",
    "Sparsity",
    "char",
    "counterfactual_success_rate",
    # Optional explainability efficiency (flag-gated in run_*_explain.py).
    "AvgExplainTime",
    "AvgOracleCalls",
)


def parse_trial_list(spec: str) -> list[int]:
    """Parse '0,1,2' or 'all' into trial ids."""

    text = spec.strip().lower()
    if text in {"all", "*"}:
        return [0, 1, 2, 3, 4]
    trials = sorted({int(part) for part in text.split(",") if part.strip()})
    if not trials or any(trial < 0 or trial > 4 for trial in trials):
        raise ValueError("trials must be in [0, 4] or 'all'")
    return trials


def select_true_positives(
    items: Sequence,
    score_index: int,
    num_explanations: int,
    sample_mode: str = "random",
    seed: int = 42,
    label_index: int | None = None,
    threshold: float | None = None,
    margin_quantile_low: float = 0.20,
    margin_quantile_high: float = 0.80,
) -> list:
    """Select explanation targets from true-positive candidates.

    sample_mode:
      - all: every true positive
      - top: highest scores first
      - random: seeded uniform sample
      - stratified: balance seen/unseen labels
      - margin_stratified: keep mid-difficulty TPs by within-trial decision
        margin quantiles, then balance seen/unseen (lower cross-trial variance)
    """

    pool = list(items)
    if not pool:
        return []

    mode = sample_mode.lower()
    if mode == "all" or num_explanations < 0:
        pool.sort(key=lambda item: item[score_index], reverse=True)
        return pool

    if num_explanations >= len(pool) and mode != "margin_stratified":
        pool.sort(key=lambda item: item[score_index], reverse=True)
        return pool

    # Equalize difficulty across trials with different score calibrations.
    if mode == "margin_stratified" and threshold is not None:
        margins = np.asarray(
            [float(item[score_index]) - float(threshold) for item in pool],
            dtype=float,
        )
        positive = margins > 0
        if int(positive.sum()) >= max(4, num_explanations // 2):
            lo = float(np.quantile(margins[positive], margin_quantile_low))
            hi = float(np.quantile(margins[positive], margin_quantile_high))
            filtered = [
                item
                for item, margin in zip(pool, margins)
                if lo <= margin <= hi
            ]
            if len(filtered) >= max(4, num_explanations // 2):
                pool = filtered

    if mode == "top":
        pool.sort(key=lambda item: item[score_index], reverse=True)
        return pool[:num_explanations]

    rng = np.random.default_rng(seed)
    if mode in {"stratified", "margin_stratified"} and label_index is not None:
        seen = [item for item in pool if item[label_index] == 1]
        unseen = [item for item in pool if item[label_index] == 2]
        other = [item for item in pool if item[label_index] not in {1, 2}]
        n_seen = num_explanations // 2
        n_unseen = num_explanations - n_seen
        selected: list = []
        if seen:
            take = min(n_seen, len(seen))
            idx = rng.choice(len(seen), size=take, replace=False)
            selected.extend(seen[int(i)] for i in idx)
        if unseen:
            take = min(n_unseen, len(unseen))
            idx = rng.choice(len(unseen), size=take, replace=False)
            selected.extend(unseen[int(i)] for i in idx)
        remaining = num_explanations - len(selected)
        leftovers = [
            item for item in seen + unseen + other if item not in selected
        ]
        if remaining > 0 and leftovers:
            take = min(remaining, len(leftovers))
            idx = rng.choice(len(leftovers), size=take, replace=False)
            selected.extend(leftovers[int(i)] for i in idx)
        selected.sort(key=lambda item: item[score_index], reverse=True)
        return selected

    if mode != "random":
        raise ValueError(f"Unknown sample_mode: {sample_mode}")
    take = min(num_explanations, len(pool))
    idx = rng.choice(len(pool), size=take, replace=False)
    selected = [pool[int(i)] for i in idx]
    selected.sort(key=lambda item: item[score_index], reverse=True)
    return selected

def aggregate_trial_summaries(summaries: Sequence[dict]) -> dict:
    """Mean/std over trials for paper tables."""

    if not summaries:
        raise ValueError("No trial summaries to aggregate")

    report: dict = {
        "num_trials": len(summaries),
        "trials": [int(item.get("trial", -1)) for item in summaries],
        "total_explanations": int(
            sum(int(item.get("num_explanations", 0)) for item in summaries)
        ),
    }
    for key in METRIC_KEYS:
        values = np.asarray(
            [float(item[key]) for item in summaries if key in item],
            dtype=float,
        )
        if values.size == 0:
            continue
        report[f"{key}_mean"] = float(values.mean())
        report[f"{key}_std"] = float(values.std(ddof=1)) if values.size > 1 else 0.0
        report[f"{key}_values"] = values.tolist()

    # Weighted-by-count alternatives for Fid+/Fid-/Sparsity/CF (optional).
    weights = np.asarray(
        [max(int(item.get("num_explanations", 0)), 0) for item in summaries],
        dtype=float,
    )
    if weights.sum() > 0:
        for key in (
            "Fid+",
            "Fid-",
            "Sparsity",
            "counterfactual_success_rate",
        ):
            values = np.asarray([float(item[key]) for item in summaries])
            report[f"{key}_weighted_mean"] = float(
                np.average(values, weights=weights)
            )
    return report


def format_mean_std(mean: float, std: float, digits: int = 4) -> str:
    return f"{mean:.{digits}f} ± {std:.{digits}f}"


def write_paper_report(
    dataset_name: str,
    trial_summaries: Sequence[dict],
    output_dir: Path,
    tag: str,
) -> dict:
    """Write JSON/CSV/Markdown paper-facing summaries."""

    output_dir.mkdir(parents=True, exist_ok=True)
    aggregate = aggregate_trial_summaries(trial_summaries)
    aggregate["dataset"] = dataset_name

    json_path = output_dir / f"{tag}_paper_summary.json"
    csv_path = output_dir / f"{tag}_paper_summary.csv"
    md_path = output_dir / f"{tag}_paper_summary.md"
    trials_csv = output_dir / f"{tag}_per_trial.csv"

    json_path.write_text(
        json.dumps(
            {"aggregate": aggregate, "per_trial": list(trial_summaries)},
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    pd.DataFrame(list(trial_summaries)).to_csv(trials_csv, index=False)

    rows = []
    for key in METRIC_KEYS:
        mean_key = f"{key}_mean"
        std_key = f"{key}_std"
        if mean_key not in aggregate:
            continue
        rows.append(
            {
                "metric": key,
                "mean": aggregate[mean_key],
                "std": aggregate[std_key],
                "mean_std": format_mean_std(
                    aggregate[mean_key],
                    aggregate[std_key],
                ),
            }
        )
    rows.append(
        {
            "metric": "num_trials",
            "mean": aggregate["num_trials"],
            "std": 0.0,
            "mean_std": str(aggregate["num_trials"]),
        }
    )
    rows.append(
        {
            "metric": "total_explanations",
            "mean": aggregate["total_explanations"],
            "std": 0.0,
            "mean_std": str(aggregate["total_explanations"]),
        }
    )
    pd.DataFrame(rows).to_csv(csv_path, index=False)

    lines = [
        f"# {dataset_name} Explainability Results",
        "",
        f"- Trials: {aggregate['trials']}",
        f"- Total explanations: {aggregate['total_explanations']}",
        "",
        "| Metric | Mean ± Std |",
        "|---|---|",
    ]
    for row in rows:
        if row["metric"] in {"num_trials", "total_explanations"}:
            continue
        lines.append(f"| {row['metric']} | {row['mean_std']} |")
    lines.append("")
    md_path.write_text("\n".join(lines), encoding="utf-8")

    aggregate["paths"] = {
        "json": str(json_path),
        "csv": str(csv_path),
        "markdown": str(md_path),
        "per_trial_csv": str(trials_csv),
    }
    return aggregate
