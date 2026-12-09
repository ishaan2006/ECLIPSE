"""Analyze E033 Stage 3 student distillation results and write summary.md."""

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
        raise FileNotFoundError("Run train/distill_stage3_student.py before analysis.py")

    config = json.loads(CONFIG_JSON.read_text(encoding="utf-8"))
    summary = config["summary"]
    fm = summary["free_metrics"]
    with RESULTS_CSV.open("r", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))

    lines = [
        "# E033 Stage 3 student distillation plus QAT summary",
        "",
        f"- Device: `{config['device']}` (`[host]`)",
        f"- Parameters: `{config['parameter_count']:,}` (`[host]`)",
        f"- Iterations: `{config['iterations']}` (batch size `{config['batch_size']}`)",
        f"- Initial bot-token loss (E032 warm-start): `{float(summary['initial_bot_token_loss']):.4f}` nats (`[host]`)",
        f"- Best distilled QAT bot-token loss: `{float(summary['best_bot_token_loss']):.4f}` nats (`[host]`)",
        f"- Story validation loss: `{float(summary['story_validation_loss']):.4f}` nats (`[host]`)",
        f"- Free-running `<end>` rate within 45 tokens: `{float(fm['end_of_reply_rate']):.4f}` (`[host]`)",
        f"- Free-running 4-gram repetition rate: `{float(fm['repetition_4gram_rate']):.4f}` (`[host]`)",
        f"- Name recall rate: `{float(fm['name_recall_rate']):.4f}` (`[host]`)",
        f"- `<calc>` syntax valid rate: `{float(fm['calc_syntax_valid_rate']):.4f}` (`[host]`)",
        f"- `<calc>` answer accuracy: `{float(fm['calc_answer_accuracy']):.4f}` (`[host]`)",
        f"- STE mode mean words/reply: `{float(fm['ste_mean_words_per_reply']):.2f}`, words/sentence: `{float(fm['ste_mean_words_per_sentence']):.2f}` (`[host]`)",
        f"- Normal mode mean words/reply: `{float(fm['normal_mean_words_per_reply']):.2f}`, words/sentence: `{float(fm['normal_mean_words_per_sentence']):.2f}` (`[host]`)",
        "",
        "| Iteration | Train total loss `[host]` | Train CE `[host]` | Train KL `[host]` | Held-out bot loss `[host]` | Story val loss `[host]` | Shifts frozen | Elapsed (s) |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: |",
    ]
    for r in rows:
        lines.append(
            f"| {int(r['iteration'])} | {float(r['train_total_loss']):.4f} | {float(r['train_ce_loss']):.4f} | "
            f"{float(r['train_kl_loss']):.4f} | {float(r['eval_bot_loss']):.4f} | {float(r['story_val_loss']):.4f} | "
            f"{int(r['shifts_frozen'])} | {float(r['elapsed_sec']):.2f} |"
        )
    SUMMARY_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
