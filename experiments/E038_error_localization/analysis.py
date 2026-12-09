"""Summarize the E038 CSV measurements and record the gated outcomes."""
from __future__ import annotations

import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parent
rows = list(csv.DictReader((ROOT / "results.csv").open(newline="", encoding="utf-8")))
loop_rows = [row for row in rows if row["substep"] == "a_loop" and row["model"] == "student"]
loop_gate = any(float(row["value"]) >= 0.05 for row in loop_rows)
cosines = [float(row["value"]) for row in rows if row["metric"] == "split_cosine"]
top2 = next(float(row["value"]) for row in rows if row["metric"] == "top2_norm_share")
k_rows = [row for row in rows if row["substep"] == "d_k_sweep" and row["metric"] == "selection_answer_correct_rows" and int(row["mode"]) > 32]
k_gate = any(int(row["value"]) >= 81 for row in k_rows)
body = [
    "# E038 gate summary",
    "",
    "Measurements are `[host]`.",
    "",
    f"- Student loop gate: {'PASS' if loop_gate else 'FAIL'}",
    f"- Digit-direction stability gate: {'PASS' if cosines and min(cosines) >= 0.7 else 'FAIL'}",
    f"- Digit-direction concentration gate: {'PASS' if top2 >= 0.5 else 'FAIL'} (top-two norm share {top2:.4f})",
    f"- `k>32` gain gate: {'PASS' if k_gate else 'FAIL'}",
    "- Copy check: diagnostic only; no edit gate.",
]
(ROOT / "summary.md").write_text("\n".join(body) + "\n", encoding="utf-8")
