"""R34 corpus composition and declared/realized mixture summaries [host]."""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path


def _fields(row: dict) -> tuple[str | None, str | None, str | None, tuple[int, ...], str]:
    category = row.get("category") if isinstance(row.get("category"), str) else None
    turns = row.get("turns", [])
    user = next((t.get("text") for t in turns if isinstance(t, dict) and t.get("role") == "user"), row.get("text", ""))
    expr = row.get("expression") or row.get("gold_expression")
    if not expr:
        answer = next((t.get("text", "") for t in turns if isinstance(t, dict) and t.get("role") in ("bot", "assistant")), "")
        match = re.search(r"<calc>(.*?)</calc>", answer, re.IGNORECASE | re.DOTALL)
        expr = match.group(1) if match else ""
    expr = expr if isinstance(expr, str) else ""
    operator = "".join(c for c in expr if c in "+-*/%") or None
    digit_lengths = tuple(len(d) for d in re.findall(r"\d+", expr))
    template = re.sub(r"\d+", "#", " ".join(str(user).casefold().split())) if user else None
    return category, operator, template, digit_lengths, expr


def explore_mixture(rows: list[dict], *, weights: dict[str, float] | None = None,
                    realized_batch_rows: list[dict] | None = None) -> dict:
    """Return exact count buckets and effective weighted mass; null means unknown."""
    if weights is not None and any(not isinstance(v, (int, float)) or v < 0 for v in weights.values()):
        raise ValueError("mixture weights must be finite non-negative numbers")
    categories: Counter = Counter()
    operators: Counter = Counter()
    digit_lengths: Counter = Counter()
    templates: Counter = Counter()
    unknown_categories = 0
    row_categories: list[str | None] = []
    for row in rows:
        category, operator, template, lengths, _ = _fields(row)
        row_categories.append(category)
        if category is None:
            unknown_categories += 1
        else:
            categories[category] += 1
        operators[operator if operator is not None else "unknown"] += 1
        digit_lengths["/".join(map(str, lengths)) if lengths else "unknown"] += 1
        templates[template if template is not None else "unknown"] += 1
    weighted_mass = None if weights is None else sum(weights.get(c, 1.0) for c in row_categories if c is not None)
    weighted_mass_known_rows = None if weights is None else sum(c is not None for c in row_categories)
    realized = None
    if realized_batch_rows is not None:
        realized_counts: Counter = Counter()
        for row in realized_batch_rows:
            source = row.get("category")
            realized_counts[source if isinstance(source, str) else "unknown"] += 1
        realized = dict(sorted(realized_counts.items()))
    return {"result_label": "[host]", "row_count": len(rows), "categories": dict(sorted(categories.items())),
            "unknown_category_rows": unknown_categories, "operators": dict(sorted(operators.items())),
            "digit_length_pairs": dict(sorted(digit_lengths.items())), "templates": dict(sorted(templates.items())),
            "unweighted_category_counts": dict(sorted(categories.items())), "weighted_mass": weighted_mass,
            "weighted_mass_known_rows": weighted_mass_known_rows, "realized_sampled_batch_counts": realized}


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Summarize corpus and mixture composition (R34).")
    parser.add_argument("corpus", type=Path)
    parser.add_argument("--weights", type=Path, help="JSON category-to-weight object")
    parser.add_argument("--realized-batches", type=Path)
    args = parser.parse_args(argv)
    weights = json.loads(args.weights.read_text()) if args.weights else None
    batches = _read_jsonl(args.realized_batches) if args.realized_batches else None
    print(json.dumps(explore_mixture(_read_jsonl(args.corpus), weights=weights, realized_batch_rows=batches),
                     indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
