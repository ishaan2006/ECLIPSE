"""Expression and operator-occurrence confusion reports (R06)."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping
from typing import Any

from .classify import parse_expression_tree

OPERATOR_CONFUSION_VERSION = "operator-confusion-v1"
UNPARSEABLE = "<unparseable>"
MISSING = "<missing>"
EXTRA = "<extra>"
_FORBIDDEN_SPLITS = {"probe", "final_eval", "frozen_probe", "protected", "held_out", "held-out"}


def _walk(node: Any) -> list[tuple[str, Any, Any]]:
    if node is None or node[0] == "num": return []
    if node[0] == "neg": return _walk(node[1])
    left, right = node[2], node[3]
    return _walk(left) + [(node[1], left, right)] + _walk(right)


def _shape(node: Any) -> Any:
    if node[0] == "num": return ("num",)
    if node[0] == "neg": return ("neg", _shape(node[1]))
    return ("bin", node[1], _shape(node[2]), _shape(node[3]))


def _expression_signature(node: Any, task_direction: str | None) -> str:
    operators = [item[0] for item in _walk(node)]
    direction = ""
    if (task_direction is not None and node[0] == "bin"
            and node[2][0] == "num" and node[3][0] == "num"):
        direction = f";operands={node[2][1]},{node[3][1]}"
    return ("operators=" + "".join(operators or ["<no_operator>"]) + direction)


def _align(gold: Any, predicted: Any, task_direction: str | None) -> list[tuple[str, str]]:
    gold_ops = _walk(gold)
    pred_ops = _walk(predicted)
    if not gold_ops:
        return [("<no_operator>", pred_ops[0][0] if pred_ops else "<no_operator>")]
    if len(gold_ops) == len(pred_ops) and _shape(gold) == _shape(predicted):
        return [(gold[0], pred[0]) for gold, pred in zip(gold_ops, pred_ops)]
    aligned = [(g[0], p[0]) for g, p in zip(gold_ops, pred_ops)]
    aligned.extend((g[0], MISSING) for g in gold_ops[len(pred_ops):])
    aligned.extend((EXTRA, p[0]) for p in pred_ops[len(gold_ops):])
    return aligned


def _matrix(counts: Counter[tuple[str, str]], labels: set[str], denominator: int) -> dict[str, Any]:
    labels.update(source for source, _ in counts)
    labels.update(target for _, target in counts)
    cells = []
    for source in sorted(labels):
        row_total = sum(count for (src, _), count in counts.items() if src == source)
        cells.append({"gold": source, "denominator": row_total,
                      "predicted": {target: counts[(source, target)] for target in sorted(labels)},
                      "row_rates": {target: (counts[(source, target)] / row_total if row_total else None)
                                    for target in sorted(labels)}})
    return {"labels": sorted(labels), "cells": cells, "total_denominator": denominator}


def operator_confusion(rows: Iterable[Mapping[str, Any]], *, task_direction: str | None = None) -> dict[str, Any]:
    """Analyze saved rows with ``gold_expression`` and ``predicted_expression`` strings.

    All rows remain in the expression denominator. Failed parsing is represented by
    an unparseable predicted column and a synthetic expression-level row.
    """
    if task_direction not in (None, "preserve_operand_order", "allow_operand_reversal"):
        raise ValueError("unknown task_direction")
    expression = Counter()
    occurrences = Counter()
    expression_labels: set[str] = set()
    occurrence_labels: set[str] = set()
    seen: set[str] = set()
    row_count = 0
    for ordinal, row in enumerate(rows):
        if not isinstance(row, Mapping): raise TypeError("each eval row must be an object")
        if row.get("split") in _FORBIDDEN_SPLITS:
            raise ValueError(f"protected split {row.get('split')!r} cannot be analyzed")
        row_id = str(row.get("row_id", ordinal))
        if row_id in seen: raise ValueError(f"duplicate row_id {row_id!r}")
        seen.add(row_id); row_count += 1
        gold_text = row.get("gold_expression")
        pred_text = row.get("predicted_expression")
        gold = parse_expression_tree(gold_text) if isinstance(gold_text, str) else None
        pred = parse_expression_tree(pred_text) if isinstance(pred_text, str) else None
        gold_label = UNPARSEABLE if gold is None else _expression_signature(gold, task_direction)
        pred_label = UNPARSEABLE if pred is None else _expression_signature(pred, task_direction)
        expression[(gold_label, pred_label)] += 1
        expression_labels.update((gold_label, pred_label))
        gold_ops = _walk(gold)
        pred_ops = _walk(pred)
        if gold is None:
            # Gold-unparseable is itself retained as a source row; prediction cannot be trusted as aligned.
            occurrences[(UNPARSEABLE, UNPARSEABLE if pred is None else EXTRA)] += max(1, len(pred_ops))
            occurrence_labels.update((UNPARSEABLE, UNPARSEABLE if pred is None else EXTRA))
            continue
        if pred is None:
            pairs = [(op, UNPARSEABLE) for op, _, _ in gold_ops] or [("<no_operator>", UNPARSEABLE)]
        else:
            pairs = _align(gold, pred, task_direction)
            if not pairs:
                pairs = [("<no_operator>", "<no_operator>")]
        for source, target in pairs:
            occurrences[(source, target)] += 1
            occurrence_labels.update((source, target))
    return {"schema": OPERATOR_CONFUSION_VERSION, "row_count": row_count,
            "expression_level": _matrix(expression, expression_labels, row_count),
            "occurrence_level": _matrix(occurrences, occurrence_labels, sum(occurrences.values())),
            "task_direction": task_direction}
