"""O25 / R25 constrained decoding simulator: acceptance test (written before the implementation).

Gate (R25): prefix collisions, invalid continuations, negative numbers and forced fallback pass deterministic fixtures;
no gold expression is used for decoding; the effectiveness gate is measured, not presumed (not run here: E039 needs
confirmation). Only the simulator is built; these tests use synthetic logits and never load the model.
"""

from __future__ import annotations

import numpy as np

from tools.ffn_observatory.research.constrained_decoding import (
    CONSTRAINT_VERSION,
    allowed_numbers,
    constrained_greedy,
    constrained_step,
    prompt_numbers,
    token_allowed,
)

PIECES = {0: "</s>", 1: "<calc>", 2: "</calc>", 3: "3", 4: "5", 5: "1", 6: "35", 7: "351", 8: "+", 9: "x",
          10: "-", 11: "9", 12: " "}
END = 0


def logits_favouring(*token_ids: int, size: int = 13) -> np.ndarray:
    values = np.zeros(size)
    for rank, token in enumerate(token_ids):
        values[token] = 10.0 - rank
    return values


def test_prompt_numbers_come_from_the_prompt_only() -> None:
    assert prompt_numbers("add 351 and 7, then 3 more") == frozenset({"351", "7", "3"})
    assert allowed_numbers("what is 12 + 3") == frozenset({"12", "3"})
    # gold is never an input: changing a gold expression cannot change the allowed set
    assert allowed_numbers("what is 12 + 3", constants=("2",)) == frozenset({"12", "3", "2"})


def test_prefix_collision_allows_continuation_and_termination_only_where_valid() -> None:
    allowed = frozenset({"3", "351"})
    inside_after_3 = ("3",)  # state: inside calc, current number "3"
    assert token_allowed(inside_after_3, "5", allowed) is True     # "35" is a prefix of "351"
    assert token_allowed(inside_after_3, "+", allowed) is True     # "3" is a complete allowed number
    assert token_allowed(inside_after_3, "7", allowed) is False    # "37" is not a prefix of any allowed number
    after_35 = ("35",)
    assert token_allowed(after_35, "1", allowed) is True           # complete the 351
    assert token_allowed(after_35, "+", allowed) is False          # "35" is not an allowed number on its own


def test_invalid_continuations_inside_calc_are_refused() -> None:
    allowed = frozenset({"3"})
    assert token_allowed(("",), "x", allowed) is False             # letters are not in the expression grammar
    assert token_allowed(("",), "+", allowed) is True              # operators are always in grammar


def test_negative_numbers_allow_a_unary_minus_before_an_allowed_number() -> None:
    allowed = frozenset({"3"})
    assert token_allowed(("",), "-", allowed) is True
    # the state is the digits of the current number; a minus sign is an operator, so after it no number is in progress
    assert token_allowed(("",), "3", allowed) is True
    assert token_allowed(("",), "9", allowed) is False             # 9 is not allowed


def test_step_chooses_the_best_allowed_token_and_logs_nothing_when_constrained() -> None:
    allowed = frozenset({"3", "351"})
    logits = logits_favouring(9, 4, 3)                              # 'x' ranks first, then '5', then '3'
    token, outcome = constrained_step(logits, pieces=PIECES, state=("3",), allowed=allowed)
    assert token == 4 and outcome["outcome"] == "constrained"


def test_forced_fallback_is_logged_with_reason_position_and_candidates() -> None:
    allowed = frozenset()                                           # no prompt numbers and no constants
    logits = logits_favouring(3, 8)                                 # the model wants a digit
    token, outcome = constrained_step(logits, pieces=PIECES, state=("",), allowed=allowed, position=4)
    assert outcome["outcome"] == "fallback_unconstrained"
    assert outcome["position"] == 4
    assert outcome["allowed_candidates"] == []
    assert "no allowed token" in outcome["reason"]
    assert token == 3                                               # unconstrained argmax is what the fallback chooses


def test_constrained_greedy_runs_a_full_calc_span_under_the_constraint() -> None:
    allowed = frozenset({"3", "5"})
    script = [
        logits_favouring(1),              # <calc>
        logits_favouring(3),              # 3
        logits_favouring(8),              # +
        logits_favouring(4),              # 5
        logits_favouring(2),              # </calc>
        logits_favouring(END),            # end
    ]
    steps = iter(script)

    def logits_fn(step, generated):
        return next(steps)

    result = constrained_greedy(logits_fn, pieces=PIECES, allowed=allowed, max_steps=10, end_token=END)
    assert result["tokens"] == [1, 3, 8, 4, 2, END]
    assert result["fallbacks"] == []


def test_constraint_version_is_recorded() -> None:
    assert CONSTRAINT_VERSION == "constrained-calc-v1"
