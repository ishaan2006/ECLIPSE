"""O26 report over saved selection records (read-only; no model run, no eval rows).

    PYTHONPATH=$PWD .venv/bin/python -m tools.ffn_observatory.research.oracle_report \
        --records experiments/O1_selection_baseline/records_raw_no_injection.jsonl \
        --output experiments/O26_oracle_copy
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from tools.ffn_observatory.research.oracle_copy import ORACLE_VERSION, extract_calc_expression, oracle_verdict


def report(records: list[dict]) -> dict:
    identity_correct = 0
    oracle_correct = 0
    statuses: Counter = Counter()
    remaining: Counter = Counter()
    rows = []
    for record in records:
        gold_expression = extract_calc_expression(record["gold"] or "")
        produced_expression = extract_calc_expression(record["output"] or "")
        identity = bool(record["verdict"]["numerical_correct"])
        identity_correct += identity
        if produced_expression is None or gold_expression is None:
            status = "no_calc_span_in_gold" if gold_expression is None else "no_calc_span_in_output"
            verdict = {"oracle_status": status, "oracle_expression": None, "oracle_numerically_correct": False,
                       "remaining_failure_class": "no_expression"}
        else:
            verdict = oracle_verdict(gold=gold_expression, produced=produced_expression,
                                     gold_result=record["gold_result"])
        oracle_correct += bool(verdict["oracle_numerically_correct"])
        statuses[verdict["oracle_status"]] += 1
        if not verdict["oracle_numerically_correct"]:
            remaining[verdict["remaining_failure_class"] or "unscored"] += 1
        rows.append({"row_id": record["row_id"], "identity_correct": identity,
                     "oracle_numerically_correct": verdict["oracle_numerically_correct"], **verdict})
    total = len(records)
    return {
        "label": "[host]",
        "oracle_version": ORACLE_VERSION,
        "rows": total,
        "identity_correct": identity_correct,
        "oracle_correct": oracle_correct,
        "oracle_status_counts": dict(sorted(statuses.items())),
        "remaining_failure_counts_after_oracle": dict(sorted(remaining.items())),
        "note": "diagnostic ceiling on selection rows only; not deployable; the historical 130/150 is not used",
        "per_row": rows,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--records", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    arguments = parser.parse_args(argv)
    records = [json.loads(line) for line in arguments.records.read_text(encoding="utf-8").splitlines() if line.strip()]
    if any(record.get("split") != "selection" for record in records):
        raise SystemExit("refusing: records must all come from the selection split")
    result = report(records)
    arguments.output.mkdir(parents=True, exist_ok=True)
    (arguments.output / "summary.json").write_text(json.dumps({k: v for k, v in result.items() if k != "per_row"},
                                                              indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (arguments.output / "per_row.jsonl").write_text("\n".join(json.dumps(r, sort_keys=True) for r in result["per_row"])
                                                    + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "per_row"}, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
