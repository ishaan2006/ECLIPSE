"""Write a small summary from the separate R1 injected-mode census."""
from __future__ import annotations

import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parent
rows = list(csv.DictReader((ROOT / "results.csv").open(newline="", encoding="utf-8")))
rate = next(float(row["value"]) for row in rows if row["metric"] == "repeat_rate")
count = next(int(row["value"]) for row in rows if row["metric"] == "repeat_rows")
n = next(int(row["n"]) for row in rows if row["metric"] == "repeat_rows")
(ROOT / "summary.md").write_text(
    f"# R1 injected-mode census\n\n[host] repeated `</calc>` replies: {count}/{n} ({rate:.4%}).\n",
    encoding="utf-8",
)
