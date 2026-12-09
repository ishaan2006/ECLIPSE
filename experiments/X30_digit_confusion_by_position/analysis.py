"""X30: digit confusion and accuracy by digit position and number length [host], from existing O1 selection records.

Run from the repository root: python experiments/X30_digit_confusion_by_position/analysis.py

Conventions (fixed here, not tuned after seeing data):
- Source main: records_shipped_runtime_injection.jsonl; second: records_raw_no_injection.jsonl.
- Expected = digits of `gold_result`; produced = digits of `evaluated_result` (minus signs dropped). Rows with a
  null/non-numeric gold or produced result (syntax invalid, evaluator error) are listed separately, not scored.
- Digits are aligned from the RIGHT (position 0 = units). A produced string shorter than expected yields "none".
- Row correctness is the recorded `verdict.numerical_correct`; it is never re-judged.
"""
from __future__ import annotations

import collections
import csv
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
RECORDS = HERE.parent / "O1_selection_baseline"
SOURCES = {"shipped_runtime_injection": "records_shipped_runtime_injection.jsonl",
           "raw_no_injection": "records_raw_no_injection.jsonl"}
INTEGER = re.compile(r"^-?\d+$")


def load(name: str) -> list[dict]:
    return [json.loads(line) for line in (RECORDS / name).read_text().splitlines() if line.strip()]


def digits(value) -> str | None:
    if value is None or not INTEGER.match(str(value).strip()):
        return None
    return str(value).strip().lstrip("-")


def analyse(rows: list[dict]) -> dict:
    scored, unscored = [], []
    for row in rows:
        expected, produced = digits(row["gold_result"]), digits(row["evaluated_result"])
        (scored if expected is not None and produced is not None else unscored).append((row, expected, produced))
    confusion = collections.Counter()
    by_right = collections.defaultdict(lambda: [0, 0])  # position from right -> [matches, total]
    by_left = collections.defaultdict(lambda: [0, 0])
    by_length_digits = collections.defaultdict(lambda: [0, 0])
    by_length_rows = collections.defaultdict(lambda: [0, 0])  # gold length -> [recorded correct, rows]
    length_mismatch_rows = 0
    leftmost_mismatch = rightmost_mismatch = 0
    for row, expected, produced in scored:
        length = len(expected)
        by_length_rows[length][1] += 1
        by_length_rows[length][0] += bool(row["verdict"]["numerical_correct"])
        length_mismatch_rows += len(produced) != length
        for right_index in range(length):
            e = expected[length - 1 - right_index]
            p = produced[len(produced) - 1 - right_index] if right_index < len(produced) else "none"
            confusion[(e, p)] += 1
            ok = e == p
            by_right[right_index][1] += 1
            by_right[right_index][0] += ok
            left_index = length - 1 - right_index
            by_left[left_index][1] += 1
            by_left[left_index][0] += ok
            by_length_digits[length][1] += 1
            by_length_digits[length][0] += ok
            if not ok and right_index == 0:
                rightmost_mismatch += 1
            if not ok and right_index == length - 1:
                leftmost_mismatch += 1
    off = {k: v for k, v in confusion.items() if k[0] != k[1]}
    total_mismatch = sum(off.values())
    top_pair = max(off.items(), key=lambda kv: kv[1]) if off else (None, 0)
    short = [v for k, v in by_length_rows.items() if k <= 2]
    long = [v for k, v in by_length_rows.items() if k >= 3]
    rate = lambda parts: (sum(p[0] for p in parts), sum(p[1] for p in parts))
    return {
        "rows_total": len(rows), "rows_scored": len(scored), "rows_unscored": len(unscored),
        "rows_with_length_mismatch": length_mismatch_rows,
        "confusion": {f"{e}->{p}": v for (e, p), v in sorted(confusion.items())},
        "digit_mismatches": total_mismatch,
        "top_offdiagonal_pair": {"pair": None if top_pair[0] is None else f"{top_pair[0][0]}->{top_pair[0][1]}",
                                 "count": top_pair[1],
                                 "share": top_pair[1] / total_mismatch if total_mismatch else None},
        "digit_accuracy_by_position_from_right": {k: by_right[k] for k in sorted(by_right)},
        "digit_accuracy_by_position_from_left": {k: by_left[k] for k in sorted(by_left)},
        "digit_accuracy_by_gold_length": {k: by_length_digits[k] for k in sorted(by_length_digits)},
        "row_accuracy_by_gold_length": {k: by_length_rows[k] for k in sorted(by_length_rows)},
        "row_accuracy_len_le2": rate(short), "row_accuracy_len_ge3": rate(long),
        "leftmost_digit_mismatches": leftmost_mismatch, "rightmost_digit_mismatches": rightmost_mismatch,
    }


def main() -> None:
    summary = {name: analyse(load(file)) for name, file in SOURCES.items()}
    (HERE / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    with (HERE / "results.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["source", "table", "key", "correct_or_match", "total", "label"])
        for name, result in summary.items():
            for table in ("digit_accuracy_by_position_from_right", "digit_accuracy_by_position_from_left",
                          "digit_accuracy_by_gold_length", "row_accuracy_by_gold_length"):
                for key, (hit, total) in result[table].items():
                    writer.writerow([name, table, key, hit, total, "[host]"])
            for key, count in result["confusion"].items():
                writer.writerow([name, "confusion_expected_to_produced", key, count, "", "[host]"])
    for name, result in summary.items():
        print(name, {k: v for k, v in result.items() if k not in ("confusion",)})


if __name__ == "__main__":
    main()
