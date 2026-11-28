from __future__ import annotations

"""Run paper-scale explainability experiments for MUTAG and Weibo."""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PYTHON = sys.executable


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--datasets",
        default="mutag,weibo",
        help="Comma-separated: mutag,weibo",
    )
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--mutag-explanations", type=int, default=-1)
    parser.add_argument("--weibo-explanations", type=int, default=40)
    parser.add_argument("--trials", default="all")
    return parser.parse_args()


def run(cmd: list[str]) -> None:
    print("\n>>>", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=str(PROJECT_ROOT), check=True)


def main() -> None:
    cli = parse_args()
    stamp = time.strftime("%Y%m%d_%H%M%S")
    datasets = [item.strip().lower() for item in cli.datasets.split(",") if item.strip()]
    summaries = {}

    if "mutag" in datasets:
        tag = f"mutag_paper_{stamp}"
        run(
            [
                PYTHON,
                "scripts/run_mutag_explain.py",
                "--trials",
                cli.trials,
                "--num-explanations",
                str(cli.mutag_explanations),
                "--sample-mode",
                "all",
                "--device",
                cli.device,
                "--run-tag",
                tag,
            ]
        )
        path = PROJECT_ROOT / "results" / "explain" / "mutag" / f"{tag}_paper_summary.json"
        summaries["MUTAG"] = json.loads(path.read_text(encoding="utf-8"))

    if "weibo" in datasets:
        tag = f"weibo_paper_{stamp}"
        run(
            [
                PYTHON,
                "scripts/run_weibo_explain.py",
                "--trials",
                cli.trials,
                "--num-explanations",
                str(cli.weibo_explanations),
                "--sample-mode",
                "margin_stratified",
                "--device",
                cli.device,
                "--run-tag",
                tag,
            ]
        )
        path = PROJECT_ROOT / "results" / "explain" / "weibo" / f"{tag}_paper_summary.json"
        summaries["Weibo"] = json.loads(path.read_text(encoding="utf-8"))

    combined_dir = PROJECT_ROOT / "results" / "explain" / "paper"
    combined_dir.mkdir(parents=True, exist_ok=True)
    out = combined_dir / f"combined_paper_summary_{stamp}.json"
    out.write_text(json.dumps(summaries, indent=2, ensure_ascii=False), encoding="utf-8")

    lines = [
        "# IMLGAD-OS Explainability Paper Results",
        "",
        "Metrics are mean ± std over trials.",
        "",
    ]
    for name, payload in summaries.items():
        agg = payload["aggregate"]
        lines.extend(
            [
                f"## {name}",
                "",
                f"- Trials: {agg['trials']}",
                f"- Total explanations: {agg['total_explanations']}",
                "",
                "| Metric | Mean ± Std |",
                "|---|---|",
            ]
        )
        for key in (
            "Fid+",
            "Fid-",
            "AUFSC+",
            "AUFSC-",
            "Sparsity",
            "char",
            "counterfactual_success_rate",
        ):
            mean = agg[f"{key}_mean"]
            std = agg[f"{key}_std"]
            lines.append(f"| {key} | {mean:.4f} ± {std:.4f} |")
        lines.append("")

    md = combined_dir / f"combined_paper_summary_{stamp}.md"
    md.write_text("\n".join(lines), encoding="utf-8")
    print(f"\nCombined summary: {md}")


if __name__ == "__main__":
    main()
