"""E039 components: class mapping, constrained shipped-mode generation, fallback monitor, class transitions [host].

Shipped mode = runtime result injection: after </calc> the runtime evaluates the span and inserts its result tokens.
Constraint (O25): inside <calc>, numbers must be prompt numbers (the constant set is empty in this run).
Fallback: a decision inside a span with no allowed token, or an empty allowed set, is logged and taken unconstrained.
"""

from __future__ import annotations

from tools.ffn_observatory.research.classify import classify_expression_pair
from tools.ffn_observatory.research.constrained_decoding import _advance, constrained_step

FALLBACK_ALARM_RATE = 0.05
CLASS_A, CLASS_B, CLASS_D = "A", "B", "D"
STRUCTURAL_LABELS = ("operator_substitution", "direction_reversal", "placement_change")


def failure_class(gold: str | None, produced: str | None) -> str:
    """Plan class from the O2 classifier labels: A literal only, B literal plus structure, D structure without literal."""
    if gold is None:
        return "unscored"
    if produced is None:
        return "syntax_or_no_calc"
    result = classify_expression_pair(gold=gold, produced=produced)
    if result.primary == "syntax":
        return "syntax_or_no_calc"
    if result.primary == "none":
        return "correct"
    labels = set(result.labels)
    literal = "literal_change" in labels
    structural = bool(labels & set(STRUCTURAL_LABELS))
    if literal and structural:
        return CLASS_B
    if literal:
        return CLASS_A
    if "operator_substitution" in labels or "direction_reversal" in labels:
        return CLASS_D
    if structural:
        return "other_structure"
    return "other"


def generate_constrained_shipped(logits_fn, *, prompt_ids, pieces, allowed, inject, evaluate, open_token,
                                 close_token, end_token, max_new_tokens) -> dict:
    """Greedy shipped-mode generation with the number constraint inside spans and runtime injection after each span.

    logits_fn(context_ids) returns one logit row. inject(result_text) returns the result token ids. evaluate(expression)
    returns the runtime result text. Every decision taken inside a span is counted; each fallback is logged.
    """
    generated: list[int] = []
    inside = False
    current = ""
    buffer = ""
    decision_steps = 0
    fallbacks: list[dict] = []
    expression = None
    injected = None
    ended = False
    while len(generated) < max_new_tokens:
        logits = logits_fn(list(prompt_ids) + generated)
        if inside:
            decision_steps += 1
            token, outcome = constrained_step(logits, pieces=pieces, state=(current,), allowed=allowed,
                                              position=len(generated))
            if outcome["outcome"] != "constrained":
                fallbacks.append(outcome)
        else:
            token = int(max(range(len(logits)), key=lambda index: logits[index]))
        generated.append(token)
        if token == end_token:
            ended = True
            break
        if not inside and token == open_token:
            inside, current, buffer = True, "", ""
        elif inside and token == close_token:
            inside = False
            if expression is None:
                expression = buffer
            injected = evaluate(buffer)
            for result_token in inject(injected):
                if len(generated) < max_new_tokens:
                    generated.append(result_token)
            current, buffer = "", ""
        elif inside:
            text = pieces.get(token, "")
            buffer += text
            current, _ = _advance(current, text, allowed)
    return {"generated": generated, "ended": ended, "expression": expression, "injected_result": injected,
            "decision_steps": decision_steps, "fallbacks": fallbacks}


def fallback_summary(rows: list[dict]) -> dict:
    """Fallback rate = fallback decisions / decisions inside spans. Zero opportunities are unknown, never zero."""
    decisions = sum(row["decision_steps"] for row in rows)
    fallback_count = sum(len(row["fallbacks"]) for row in rows)
    rows_with_fallback = sum(1 for row in rows if row["fallbacks"])
    rate = None if decisions == 0 else fallback_count / decisions
    return {
        "decision_steps": decisions,
        "fallback_decisions": fallback_count,
        "fallback_rate": rate,
        "rows_with_fallback": rows_with_fallback,
        "alarm": None if rate is None else rate > FALLBACK_ALARM_RATE,
    }


def transition_summary(baseline: list[dict], candidate: list[dict]) -> dict:
    """Class A rows fixed; rows that moved into B or D; per-category correct counts (by baseline category)."""
    base = {row["row_id"]: row for row in baseline}
    cand = {row["row_id"]: row for row in candidate}
    if set(base) != set(cand):
        raise ValueError("baseline and candidate row sets differ")
    fixed_a = sum(1 for key in base if base[key]["class"] == CLASS_A and cand[key]["correct"])
    moved = sum(1 for key in base if cand[key]["class"] in (CLASS_B, CLASS_D)
                and base[key]["class"] not in (CLASS_B, CLASS_D))
    per_category: dict[str, dict] = {}
    for key in sorted(base):
        bucket = per_category.setdefault(base[key]["category"], {"baseline_correct": 0, "candidate_correct": 0, "rows": 0})
        bucket["rows"] += 1
        bucket["baseline_correct"] += int(bool(base[key]["correct"]))
        bucket["candidate_correct"] += int(bool(cand[key]["correct"]))
    return {"class_A_fixed": fixed_a, "moved_into_B_or_D": moved, "per_category": per_category}
