"""X29: regenerate summary.json/results.csv from the two decode runs in build/x29 and the gap CLI [host]/[host-int].

Run from the repository root after the commands in README.md:
    python experiments/X29_integer_vs_qat_gap/analysis.py
"""
from __future__ import annotations

import csv
import json
import subprocess
import sys
from pathlib import Path

from tools.ffn_observatory.research.decode_run_to_parity_side_files import compare_generated_tokens

HERE = Path(__file__).resolve().parent
BUILD = Path("build/x29")


def main() -> None:
    qat = json.loads((BUILD / "qat.json").read_text())
    integer = json.loads((BUILD / "int8.json").read_text())
    gap = json.loads(subprocess.run(
        [sys.executable, "-m", "tools.ffn_observatory.research.integer_parity_cli", "gap",
         "--qat", str(BUILD / "sides/qat.jsonl"), "--integer", str(BUILD / "sides/integer.jsonl"),
         "--expected-rows", "133"], capture_output=True, text=True, check=True).stdout)
    tokens = compare_generated_tokens(qat, integer)
    by_index = {r["row_index"]: r for r in qat["records"]}
    discordant = [i for i, r in enumerate(integer["records"])
                  if r["answer_correct"] != by_index[r["row_index"]]["answer_correct"]]
    summary = {"gap": gap, "token_comparison": tokens, "discordant_row_indices": discordant,
               "checkpoint_sha256": qat["summary"]["checkpoint_sha256"],
               "decode_mode": "numbers_whole_keep929", "labels": {"qat": "[host]", "integer": "[host-int]"}}
    (HERE / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    rows = [("qat_correct", gap["qat_correct"], "[host]"), ("integer_correct", gap["integer_correct"], "[host-int]"),
            ("signed_gap_rows", gap["signed_gap_rows"], "[host-int]"),
            ("qat_only_correct", gap["paired_counts"]["qat_only_correct"], "[host-int]"),
            ("integer_only_correct", gap["paired_counts"]["integer_only_correct"], "[host-int]"),
            ("rows_with_differing_generated_tokens", tokens["rows_differing"], "[host-int]"),
            ("token_positions_differing_total", tokens["tokens_differing_total"], "[host-int]")]
    with (HERE / "results.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["metric", "value", "label"])
        writer.writerows(rows)
    print(json.dumps(summary["gap"]["paired_counts"]), tokens["rows_differing"], gap["e044_gate"])


if __name__ == "__main__":
    main()
