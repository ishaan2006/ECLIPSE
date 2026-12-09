"""Analyze E029 Stage 3 teacher pretraining results and write summary.md."""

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
        raise FileNotFoundError("Run train/train_stage3_teacher.py before analysis.py")

    config = json.loads(CONFIG_JSON.read_text(encoding="utf-8"))
    summary = config["summary"]
    with RESULTS_CSV.open("r", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))

    lines = [
        "# E029 Stage 3 teacher pretraining summary",
        "",
        f"- Device: `{config['device']}` (`[host]`)",
        f"- Parameters: `{config['parameter_count']:,}` (`dim=512, n_layers=8, n_heads=8, n_kv_heads=2, hidden_dim=1408, vocab_size=1024, max_seq_len=128`)",
        f"- Iterations: `{config['iterations']}` (batch size `{config['batch_size']}`, `{summary['tokens_seen']:,}` tokens total)",
        f"- Initial validation loss: `{float(summary['initial_validation_loss']):.4f}` nats (`[host]`)",
        f"- Final validation loss: `{float(summary['final_validation_loss']):.4f}` nats (`[host]`)",
        f"- Best validation loss: `{float(summary['best_validation_loss']):.4f}` nats (`[host]`)",
        "",
        "| Iteration | Tokens seen | Train batch loss (nats) `[host]` | Validation loss (nats) `[host]` | Learning rate |",
        "| ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in rows:
        lines.append(
            f"| {int(r['iteration'])} | {int(r['tokens_seen']):,} | {float(r['train_loss']):.4f} | "
            f"{float(r['validation_loss']):.4f} | {float(r['learning_rate']):.6f} |"
        )
    SUMMARY_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
