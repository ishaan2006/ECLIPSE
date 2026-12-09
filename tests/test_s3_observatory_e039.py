"""E039 run components: acceptance test (written before the run).

Class mapping (plan table, E036): A = copy error only, same shape; B = copy error plus wrong operator or shape;
D = numbers legal but wrong operator or direction; syntax or no calc. Fallback rate = fallback decisions divided by
decisions taken inside <calc> spans (outside-span steps are not constrained decisions). Shipped mode = runtime injection.
"""

from __future__ import annotations

import numpy as np

from tools.ffn_observatory.research.e039_run import (
    FALLBACK_ALARM_RATE,
    failure_class,
    fallback_summary,
    generate_constrained_shipped,
    transition_summary,
)

PIECES = {0: "</s>", 1: "<calc>", 2: "</calc>", 3: "3", 4: "5", 5: "+", 6: "4", 7: "x", 8: "7"}
END, OPEN, CLOSE = 0, 1, 2


def favour(*ids, size=9):
    values = np.zeros(size)
    for rank, token in enumerate(ids):
        values[token] = 10.0 - rank
    return values


def test_class_mapping_follows_the_plan_table() -> None:
    assert failure_class("351+905", "351+90") == "A"
    assert failure_class("366-771", "366*67") == "B"
    assert failure_class("427/7", "427*7") == "D"
    assert failure_class("-142*403", "-142+403") == "D"
    assert failure_class("351+905", "351+905") == "correct"
    assert failure_class("8*45-19", "(89*4") == "syntax_or_no_calc"
    assert failure_class("8*45-19", None) == "syntax_or_no_calc"
    assert failure_class(None, "1+1") == "unscored"


def test_shipped_generation_refuses_disallowed_digits_and_injects_the_result() -> None:
    # Inside the span the model first prefers "x" (refused), then "3" (allowed), then "+", then "4", then the close tag.
    script = iter([favour(OPEN), favour(7, 3), favour(5), favour(6), favour(CLOSE), favour(END)])
    injected: list[str] = []

    def inject(result: str) -> list[int]:
        injected.append(result)
        return [8]  # one stand-in token for the runtime result

    out = generate_constrained_shipped(
        lambda context: next(script), prompt_ids=[9], pieces=PIECES, allowed=frozenset({"3", "4"}),
        inject=inject, evaluate=lambda expression: str(eval(expression)), open_token=OPEN, close_token=CLOSE,
        end_token=END, max_new_tokens=20,
    )
    assert out["expression"] == "3+4"
    assert injected == ["7"]  # 3+4 evaluates to 7 with the stand-in evaluator
    assert 8 in out["generated"]
    assert out["ended"] is True
    assert out["fallbacks"] == []


def test_fallback_is_counted_and_the_denominator_is_steps_inside_the_span_only() -> None:
    # The allowed set is empty, so every decision inside the span is a logged fallback.
    script = iter([favour(OPEN), favour(3), favour(CLOSE), favour(END)])
    out = generate_constrained_shipped(
        lambda context: next(script), prompt_ids=[9], pieces=PIECES, allowed=frozenset(),
        inject=lambda result: [], evaluate=lambda expression: "0", open_token=OPEN, close_token=CLOSE,
        end_token=END, max_new_tokens=20,
    )
    assert out["decision_steps"] == 2  # the "3" and the "</calc>" choices; the opening tag was unconstrained
    assert len(out["fallbacks"]) == 2
    summary = fallback_summary([out])
    assert summary["fallback_rate"] == 1.0
    assert summary["rows_with_fallback"] == 1
    assert summary["alarm"] is True


def test_zero_opportunities_are_unknown_not_zero() -> None:
    summary = fallback_summary([{"decision_steps": 0, "fallbacks": []}])
    assert summary["fallback_rate"] is None
    assert summary["alarm"] is None


def test_alarm_threshold_is_strictly_above_five_percent() -> None:
    assert FALLBACK_ALARM_RATE == 0.05
    assert fallback_summary([{"decision_steps": 100, "fallbacks": [{}] * 5}])["alarm"] is False
    assert fallback_summary([{"decision_steps": 100, "fallbacks": [{}] * 6}])["alarm"] is True


def test_transition_summary_counts_fixed_class_a_rows_and_rows_moved_into_b_or_d() -> None:
    baseline = [{"row_id": "a", "class": "A", "correct": False, "category": "arithmetic"},
                {"row_id": "b", "class": "correct", "correct": True, "category": "arithmetic"},
                {"row_id": "c", "class": "D", "correct": False, "category": "unit conversion"}]
    candidate = [{"row_id": "a", "class": "correct", "correct": True, "category": "arithmetic"},
                 {"row_id": "b", "class": "D", "correct": False, "category": "arithmetic"},
                 {"row_id": "c", "class": "D", "correct": False, "category": "unit conversion"}]
    summary = transition_summary(baseline, candidate)
    assert summary["class_A_fixed"] == 1
    assert summary["moved_into_B_or_D"] == 1
    assert summary["per_category"]["arithmetic"] == {"baseline_correct": 1, "candidate_correct": 1, "rows": 2}
    assert summary["per_category"]["unit conversion"] == {"baseline_correct": 0, "candidate_correct": 0, "rows": 1}


def test_plan_constant_set_is_the_v2_list_and_is_the_default() -> None:
    """The constant list is part of the specified E039 rule (research plan, E039). Pinned here so it cannot drift silently."""
    from tools.ffn_observatory.research.e039_selection_run import PLAN_CONSTANTS

    assert set(PLAN_CONSTANTS) == {1000, 60, 100, 12, 3, 7, 16, 24, 36, 5280, 3600, 168, 365, 10, 2}
    assert len(PLAN_CONSTANTS) == 15
