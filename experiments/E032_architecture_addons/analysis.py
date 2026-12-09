"""Analyze E032 add-ons and controls results and write summary.md."""

from __future__ import annotations

import json
from pathlib import Path

EXPERIMENT_DIR = Path(__file__).resolve().parent
CONFIG_JSON = EXPERIMENT_DIR / "configuration.json"
SUMMARY_MD = EXPERIMENT_DIR / "summary.md"


def main() -> None:
    if not CONFIG_JSON.is_file():
        raise FileNotFoundError("Run train/run_e032_addons.py before analysis.py")

    config = json.loads(CONFIG_JSON.read_text(encoding="utf-8"))
    lines = [
        "# E032 Stage 3 add-ons and controls summary",
        "",
        f"- Device: `{config['device']}` (`[host]`)",
        f"- Iterations per variant: `{config['iterations']}` (batch size `{config['batch_size']}`, seed `{config['seed']}`)",
        f"- Final selected variant: **`{config['winner_variant']}`**",
        "",
        "| Variant | Kept | Params `[host]` | Est. ticks/token `[ESTIMATE]` | Bot-token loss (nats) `[host]` | Story val loss (nats) `[host]` | Name recall `[host]` | `<end>` rate `[host]` |",
        "| --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for s in config["summaries"]:
        lines.append(
            f"| `{s['arm_name']}` | {'yes' if s.get('kept') else 'no'} | {int(s['parameters']):,} | "
            f"{float(s['estimated_ticks_32k_per_token']):,.1f} | {float(s['bot_token_loss']):.4f} | "
            f"{float(s['story_validation_loss']):.4f} | {float(s['name_recall_rate']):.3f} | "
            f"{float(s['end_of_reply_rate']):.3f} |"
        )
    SUMMARY_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
