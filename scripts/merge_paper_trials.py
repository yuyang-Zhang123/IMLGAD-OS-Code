from __future__ import annotations

"""Merge per-trial Weibo/MUTAG paper artifacts into one summary."""

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from explain.reporting import write_paper_report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=("mutag", "weibo"), required=True)
    parser.add_argument("--run-tag", required=True)
    return parser.parse_args()


def main() -> None:
    cli = parse_args()
    out_dir = PROJECT_ROOT / "results" / "explain" / cli.dataset
    trial_summaries = []
    all_details = []
    for trial in range(5):
        path = out_dir / f"{cli.run_tag}_trial{trial}.json"
        if not path.exists():
            raise FileNotFoundError(path)
        payload = json.loads(path.read_text(encoding="utf-8"))
        trial_summaries.append(payload["summary"])
        all_details.extend(payload.get("details", []))

    detail_path = out_dir / f"{cli.run_tag}_details.json"
    detail_path.write_text(
        json.dumps(all_details, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    name = "MUTAG" if cli.dataset == "mutag" else "Weibo"
    aggregate = write_paper_report(name, trial_summaries, out_dir, cli.run_tag)
    print(json.dumps(aggregate, indent=2, ensure_ascii=False))
    print(f"Merged details: {detail_path}")
    print(f"Paper summary: {aggregate['paths']['markdown']}")


if __name__ == "__main__":
    main()
