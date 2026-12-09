"""Summarize the E039 selection sweep without touching model checkpoints."""
from __future__ import annotations

import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parent
rows = list(csv.DictReader((ROOT / "results.csv").open(newline="", encoding="utf-8")))
scored = [row for row in rows if row["status"] == "scored"]
rejected = [row for row in rows if row["status"] != "scored"]
best_net = max((int(row["net"]) for row in scored), default=0)
body = [
    "# E039 selection sweep summary",
    "",
    "Measurements are `[host]`.",
    "",
    f"- Configurations scored without clamping: {len(scored)}",
    f"- Configurations rejected for clamping: {len(rejected)}",
    f"- Best paired `b-c`: {best_net}",
    f"- Any config passes `b-c >= 5` and `p < 0.1`: {'yes' if any(int(row['net']) >= 5 and float(row['sign_test_p']) < 0.1 for row in scored) else 'no'}",
    "- 150-row arithmetic eval and old eval opened: no (no winner)",
]
(ROOT / "summary.md").write_text("\n".join(body) + "\n", encoding="utf-8")
