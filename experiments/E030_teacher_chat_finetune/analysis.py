"""Analyze E030 Stage 3 teacher chat fine-tuning results and write summary.md."""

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
        raise FileNotFoundError("Run train/finetune_stage3_teacher_chat.py before analysis.py")

    config = json.loads(CONFIG_JSON.read_text(encoding="utf-8"))
    summary = config["summary"]
    with RESULTS_CSV.open("r", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))

    lines = [
        "# E030 Stage 3 teacher chat fine-tune summary",
        "",
        f"- Device: `{config['device']}` (`[host]`)",
        f"- Parameters: `{config['parameter_count']:,}` (`[host]`)",
        f"- Iterations: `{config['iterations']}` (batch size `{config['batch_size']}`)",
        f"- Held-out bot-token loss **before** fine-tuning: `{float(summary['bot_loss_before']):.4f}` nats (`[host]`)",
        f"- Held-out bot-token loss **after** fine-tuning: `{float(summary['bot_loss_after']):.4f}` nats (`[host]`)",
        f"- Held-out bot-token loss reduction: `{float(summary['bot_loss_reduction']):.4f}` nats (`[host]`)",
        f"- Free-running `<end>` rate after fine-tuning: `{float(summary['metrics_after']['end_of_reply_rate']):.4f}` (`[host]`)",
        f"- Name recall rate after fine-tuning: `{float(summary['metrics_after']['name_recall_rate']):.4f}` (`[host]`)",
        "",
        "| Iteration | Train bot loss (nats) `[host]` | Held-out eval bot loss (nats) `[host]` | Learning rate | Elapsed (s) |",
        "| ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in rows:
        lines.append(
            f"| {int(r['iteration'])} | {float(r['train_bot_loss']):.4f} | {float(r['eval_bot_loss']):.4f} | "
            f"{float(r['learning_rate']):.6f} | {float(r['elapsed_sec']):.2f} |"
        )
    SUMMARY_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
