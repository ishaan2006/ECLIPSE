"""Analyze E031 architecture bake-off results and write summary.md."""

from __future__ import annotations

import csv
import json
from pathlib import Path

EXPERIMENT_DIR = Path(__file__).resolve().parent
RESULTS_CSV = EXPERIMENT_DIR / "results.csv"
CONFIG_JSON = EXPERIMENT_DIR / "configuration.json"
SUMMARY_MD = EXPERIMENT_DIR / "summary.md"


def main() -> None:
    if not RESULTS_CSV.is_file() or not CONFIG_JSON.is_file():
        raise FileNotFoundError("Run train/run_e031_bakeoff.py before analysis.py")

    config = json.loads(CONFIG_JSON.read_text(encoding="utf-8"))
    rows_by_arm: dict[str, dict[str, str]] = {}
    with RESULTS_CSV.open("r", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            arm = row["variant_name"]
            rows_by_arm.setdefault(arm, {})[row["metric_name"]] = row["value"]

    lines = [
        "# E031 Stage 3 architecture bake-off summary",
        "",
        f"- Device: `{config['device']}` (`[host]`)",
        f"- Iterations per arm: `{config['iterations']}` (batch size `{config['batch_size']}`, seed `{config['seed']}`)",
        f"- Selected winner: **`{config['winner_arm']}`**",
        "",
        "| Arm | Params `[host]` | Est. ticks/token `[ESTIMATE]` | Bot-token loss (nats) `[host]` | Story val loss (nats) `[host]` | Name recall `[host]` | `<end>` rate `[host]` | 4-gram rep rate `[host]` |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for arm in ("pure_attention", "hybrid", "pure_recurrent"):
        m = rows_by_arm[arm]
        lines.append(
            f"| `{arm}` | {int(float(m['parameters'])):,} | {float(m['estimated_ticks_32k_per_token']):,.1f} | "
            f"{float(m['bot_token_loss']):.4f} | {float(m['story_validation_loss']):.4f} | "
            f"{float(m['name_recall_rate']):.3f} | {float(m['end_of_reply_rate']):.3f} | "
            f"{float(m['repetition_4gram_rate']):.3f} |"
        )
    SUMMARY_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
