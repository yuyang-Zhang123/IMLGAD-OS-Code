from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence


# Detection efficiency lives in src/main.py (--report-avg-train-time).
# Explanation efficiency lives in explain scripts (--report-avg-explain-time).
EFFICIENCY_METRIC_KEYS = (
    "AvgExplainTime",
    "AvgOracleCalls",
)


def train_times_path(pretrained_dir: Path, e2e_prefix: str) -> Path:
    return Path(pretrained_dir) / f"{e2e_prefix}_train_times.json"


def save_train_times(
    pretrained_dir: Path,
    e2e_prefix: str,
    per_trial_seconds: dict[int, float],
) -> Path:
    """Persist per-trial detector training wall-clock seconds."""

    path = train_times_path(pretrained_dir, e2e_prefix)
    path.parent.mkdir(parents=True, exist_ok=True)
    values = {int(k): float(v) for k, v in per_trial_seconds.items()}
    avg = (
        float(sum(values.values()) / len(values)) if values else 0.0
    )
    payload = {
        "e2e_prefix": e2e_prefix,
        "avg_seconds": avg,
        "per_trial_seconds": {str(k): v for k, v in sorted(values.items())},
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def load_train_time_for_trial(
    pretrained_dir: Path,
    e2e_prefix: str,
    trial: int,
    legacy_prefixes: Sequence[str] = (),
) -> float:
    """Load one trial's detector training time (seconds).

    Looks for ``{prefix}_train_times.json`` next to e2e checkpoints, then
    falls back to legacy prefixes used by the explain loaders.
    """

    candidates = [e2e_prefix, *legacy_prefixes]
    tried: list[Path] = []
    for prefix in candidates:
        path = train_times_path(pretrained_dir, prefix)
        tried.append(path)
        if not path.exists():
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        per_trial = payload.get("per_trial_seconds") or {}
        key = str(trial)
        if key in per_trial:
            return float(per_trial[key])
        if "avg_seconds" in payload:
            return float(payload["avg_seconds"])
        raise KeyError(
            f"No train time for trial {trial} in {path}",
        )

    tried_txt = "\n  ".join(str(p) for p in tried)
    raise FileNotFoundError(
        "Missing detector train-time sidecar.\n"
        "Re-run detection training (src/main.py --report-avg-train-time) so "
        f"{{e2e_prefix}}_train_times.json is written, or create one under "
        f"{pretrained_dir}.\nTried:\n  {tried_txt}"
    )
