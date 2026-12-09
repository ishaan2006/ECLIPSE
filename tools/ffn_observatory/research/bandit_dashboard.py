"""Strategy-arm bandit summaries [host]."""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path

from tools.ffn_observatory.research.recipe_archive import puct_score


def _wilson_interval(wins: int, tries: int, z: float = 1.959963984540054) -> tuple[float, float] | None:
    if tries == 0:
        return None
    rate = wins / tries
    denominator = 1 + z * z / tries
    center = (rate + z * z / (2 * tries)) / denominator
    margin = z * math.sqrt(rate * (1 - rate) / tries + z * z / (4 * tries * tries)) / denominator
    return center - margin, center + margin


def summarize_arms(
    records: Sequence[Mapping], *, exploration_coefficient: float,
) -> dict:
    """Aggregate completed outcomes, retaining censored rows outside outcome denominators.

    Records use arm_id, status, prior, reward_metric_version, scoring_version; completed
    rows additionally require finite reward and boolean win. Versions must be homogeneous.
    """
    if not math.isfinite(exploration_coefficient) or exploration_coefficient < 0:
        raise ValueError("exploration_coefficient must be finite and non-negative")
    if not records:
        raise ValueError("at least one arm record is required")
    versions = set()
    arms: dict[str, dict] = {}
    censored = defaultdict(int)
    total_visits = 0
    for index, row in enumerate(records):
        if not isinstance(row, Mapping):
            raise TypeError(f"record {index} must be an object")
        required = {"arm_id", "status", "prior", "reward_metric_version", "scoring_version"}
        missing = required - row.keys()
        if missing:
            raise ValueError(f"record {index} missing fields: {sorted(missing)}")
        arm_id = row["arm_id"]
        if not isinstance(arm_id, str) or not arm_id:
            raise ValueError(f"record {index} arm_id must be a non-empty string")
        prior = row["prior"]
        if isinstance(prior, bool) or not isinstance(prior, (int, float)) or not math.isfinite(prior) or prior < 0:
            raise ValueError(f"record {index} prior must be finite and non-negative")
        version = (row["reward_metric_version"], row["scoring_version"])
        if not all(isinstance(value, str) and value for value in version):
            raise ValueError(f"record {index} versions must be non-empty strings")
        versions.add(version)
        status = row["status"]
        if status not in {"completed", "running", "failed"}:
            raise ValueError(f"record {index} has unsupported status {status!r}")
        if arm_id not in arms:
            arms[arm_id] = {"arm_id": arm_id, "prior": float(prior), "tries": 0, "wins": 0,
                            "reward_sum": 0.0, "censored_runs": 0}
        elif arms[arm_id]["prior"] != float(prior):
            raise ValueError(f"arm {arm_id!r} has inconsistent priors")
        arm = arms[arm_id]
        if status != "completed":
            arm["censored_runs"] += 1
            censored[status] += 1
            continue
        reward = row.get("reward")
        win = row.get("win")
        if isinstance(reward, bool) or not isinstance(reward, (int, float)) or not math.isfinite(reward):
            raise ValueError(f"completed record {index} requires a finite reward")
        if not isinstance(win, bool):
            raise TypeError(f"completed record {index} requires boolean win")
        arm["tries"] += 1
        arm["wins"] += int(win)
        arm["reward_sum"] += float(reward)
        total_visits += 1
    if len(versions) != 1:
        raise ValueError(f"cannot compare mixed reward/scoring versions: {sorted(versions)}")
    version = next(iter(versions))
    for arm in arms.values():
        tries = arm["tries"]
        arm["win_rate"] = arm["wins"] / tries if tries else None
        interval = _wilson_interval(arm["wins"], tries)
        arm["win_rate_interval_95"] = list(interval) if interval is not None else None
        arm["mean_reward"] = arm["reward_sum"] / tries if tries else None
        arm["puct_score"] = puct_score(mean_reward=arm["mean_reward"] or 0.0, prior=arm["prior"],
                                       visits=tries, total_visits=total_visits,
                                       exploration_coefficient=exploration_coefficient)
        del arm["reward_sum"]
    return {"result_label": "[host]", "reward_metric_version": version[0], "scoring_version": version[1],
            "exploration_coefficient": exploration_coefficient, "total_completed_tries": total_visits,
            "censored_runs": dict(sorted(censored.items())), "arms": sorted(arms.values(), key=lambda a: a["arm_id"])}


def format_table(summary: Mapping) -> str:
    headers = ("ARM", "TRIES", "WINS", "WIN RATE", "95% WILSON", "MEAN REWARD", "PRIOR", "PUCT", "CENSORED")
    lines = [" | ".join(headers), "-+-".join("-" * len(header) for header in headers)]
    for arm in summary["arms"]:
        interval = arm["win_rate_interval_95"]
        win_rate = "null" if arm["win_rate"] is None else f"{arm['win_rate']:.4f}"
        interval_text = "null" if interval is None else f"[{interval[0]:.4f}, {interval[1]:.4f}]"
        reward = "null" if arm["mean_reward"] is None else f"{arm['mean_reward']:.4f}"
        lines.append(" | ".join((arm["arm_id"], str(arm["tries"]), str(arm["wins"]), win_rate, interval_text,
                                  reward, f"{arm['prior']:.4f}", f"{arm['puct_score']:.4f}", str(arm["censored_runs"]))))
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="JSON file with a records array")
    parser.add_argument("--exploration-coefficient", type=float, required=True)
    parser.add_argument("--format", choices=("json", "table"), default="table")
    arguments = parser.parse_args(argv)
    payload = json.loads(arguments.input.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or not isinstance(payload.get("records"), list):
        parser.error("input JSON must contain a records array")
    summary = summarize_arms(payload["records"], exploration_coefficient=arguments.exploration_coefficient)
    print(json.dumps(summary, indent=2, allow_nan=False) if arguments.format == "json" else format_table(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
