"""[host-int] Stage 3 `<calc>` expression constraint and its use in the chat runtime."""
from pathlib import Path

import numpy as np
import pytest

from reference.stage3_calc_constraint import (
    CALC_CLOSE_TOKEN_ID,
    CONSTRAINT_MODES,
    DIGIT_CHARACTER_BY_TOKEN_ID,
    EXPRESSION_TOKEN_IDS,
    MINUS_TOKEN_ID,
    OPEN_BRACKET_TOKEN_ID,
    PLUS_TOKEN_ID,
    STAR_TOKEN_ID,
    CalcExpressionConstraint,
    collect_context_numbers,
    expression_tokens_are_accepted,
)
from reference.stage3_calc_evaluator import evaluate_expression
from reference.stage3_chat_runtime import encode_prompt_segments, generate_chat_reply

TOKEN_ID_BY_CHARACTER = {character: token_id for token_id, character in DIGIT_CHARACTER_BY_TOKEN_ID.items()}
TOKEN_ID_BY_CHARACTER.update({"-": 981, "*": 995, "+": 997, "/": 998, "%": 1000, "(": 1003, ")": 1004})
CHARACTER_BY_TOKEN_ID = {token_id: character for character, token_id in TOKEN_ID_BY_CHARACTER.items()}
SPACE_TOKEN_ID = 929
TOKENIZER_PATH = Path(__file__).resolve().parents[1] / "datasets/stage3_tok_v1/tok_v1.model"


def tokens(expression: str) -> list[int]:
    return [TOKEN_ID_BY_CHARACTER[character] for character in expression]


def allowed_characters(constraint: CalcExpressionConstraint) -> str:
    return "".join(
        "$" if token_id == CALC_CLOSE_TOKEN_ID else CHARACTER_BY_TOKEN_ID[token_id]
        for token_id in constraint.allowed_token_ids()
    )


def test_context_numbers_are_maximal_digit_runs_with_repeats():
    context = [SPACE_TOKEN_ID, *tokens("351"), SPACE_TOKEN_ID, 155, *tokens("905"), 3, *tokens("351"), 4]
    assert collect_context_numbers(context) == ["351", "905", "351"]
    assert collect_context_numbers(tokens("12345678")) == []   # over the 7-digit literal limit
    assert collect_context_numbers([]) == []


def test_dropped_digit_is_blocked_and_the_number_must_be_completed():
    # E036 failure: gold 351+905, model wrote 351+90</calc>.
    constraint = CalcExpressionConstraint(["351", "905"], "grammar")
    for token_id in tokens("351+90"):
        constraint.advance(token_id)
    assert allowed_characters(constraint) == "5"


def test_repeated_digit_is_blocked():
    # Deployment golden failure: "what is 6 * 7?" produced 66*777.
    constraint = CalcExpressionConstraint(["6", "7"], "grammar")
    constraint.advance(TOKEN_ID_BY_CHARACTER["6"])
    assert not constraint.token_is_allowed(TOKEN_ID_BY_CHARACTER["6"])
    assert constraint.token_is_allowed(TOKEN_ID_BY_CHARACTER["0"])   # 60 is a unit constant
    assert constraint.token_is_allowed(STAR_TOKEN_ID)


def test_grammar_start_state_and_operator_alternation():
    constraint = CalcExpressionConstraint(["8", "45", "19"], "grammar")
    start = allowed_characters(constraint)
    assert "$" not in start and ")" not in start and "+" not in start
    assert "-" in start and "(" in start and "8" in start
    constraint.advance(TOKEN_ID_BY_CHARACTER["8"])
    constraint.advance(STAR_TOKEN_ID)
    assert not constraint.token_is_allowed(PLUS_TOKEN_ID)             # two binary operators in a row
    assert constraint.token_is_allowed(MINUS_TOKEN_ID)                # unary minus after an operator
    constraint.advance(MINUS_TOKEN_ID)
    assert not constraint.token_is_allowed(MINUS_TOKEN_ID)            # no double unary minus


def test_brackets_must_balance_before_the_span_closes():
    constraint = CalcExpressionConstraint(["8", "45", "19"], "grammar")
    for token_id in tokens("(8*45"):
        constraint.advance(token_id)
    assert not constraint.token_is_allowed(CALC_CLOSE_TOKEN_ID)
    constraint.advance(TOKEN_ID_BY_CHARACTER[")"])
    assert constraint.token_is_allowed(CALC_CLOSE_TOKEN_ID)
    assert not constraint.token_is_allowed(TOKEN_ID_BY_CHARACTER["1"])  # a digit cannot follow ")"
    assert not constraint.token_is_allowed(OPEN_BRACKET_TOKEN_ID)


def test_numbers_mode_has_no_grammar_but_keeps_the_operand_rule():
    constraint = CalcExpressionConstraint(["6", "7"], "numbers")
    assert constraint.token_is_allowed(CALC_CLOSE_TOKEN_ID)           # empty span is allowed without grammar
    constraint.advance(TOKEN_ID_BY_CHARACTER["6"])
    assert not constraint.token_is_allowed(TOKEN_ID_BY_CHARACTER["6"])


def test_grammar_once_counts_uses_and_never_strands_an_operator():
    constraint = CalcExpressionConstraint(["9"], "grammar_once")
    assert expression_tokens_are_accepted(tokens("12*12"), ["12"], "grammar_once")   # context once + constant once
    assert not expression_tokens_are_accepted(tokens("9*9"), ["9"], "grammar_once")
    assert expression_tokens_are_accepted(tokens("9*9"), ["9"], "grammar")
    constraint.advance(TOKEN_ID_BY_CHARACTER["9"])
    assert constraint.token_is_allowed(STAR_TOKEN_ID)                 # constants are still unused
    only_constants_spent = CalcExpressionConstraint([], "grammar_once")
    only_constants_spent.uses_left.clear()
    only_constants_spent.uses_left["5"] = 1
    only_constants_spent.advance(TOKEN_ID_BY_CHARACTER["5"])
    assert allowed_characters(only_constants_spent) == "$"            # no operator when no operand is left


@pytest.mark.parametrize("mode", ["grammar", "grammar_once"])
def test_every_walk_through_the_grammar_ends_in_a_valid_expression(mode):
    # Follow a deterministic pseudo-random walk over allowed tokens; the span must always be closable and valid.
    generator = np.random.default_rng(20261112)
    for _ in range(300):
        constraint = CalcExpressionConstraint(["351", "905", "6", "40"], mode)
        written: list[int] = []
        for _step in range(60):
            candidates = constraint.allowed_token_ids()
            assert candidates, "the grammar must never dead-end"
            closable = CALC_CLOSE_TOKEN_ID in candidates
            token_id = CALC_CLOSE_TOKEN_ID if closable and len(written) > 14 else int(generator.choice(candidates))
            constraint.advance(token_id)
            if token_id == CALC_CLOSE_TOKEN_ID:
                break
            written.append(token_id)
        else:
            continue  # still open after 60 tokens; the reply cap would cut it in the runtime
        expression = "".join(CHARACTER_BY_TOKEN_ID[token_id] for token_id in written)
        try:
            evaluate_expression(expression)
        except Exception as error:  # noqa: BLE001 - range errors and division by zero print ERR and are valid syntax
            assert type(error).__name__ == "CalcRangeError", (expression, error)


def test_unknown_mode_and_bad_numbers_fail_fast():
    with pytest.raises(ValueError, match="unknown constraint mode"):
        CalcExpressionConstraint([], "strict")
    with pytest.raises(ValueError, match="digit string"):
        CalcExpressionConstraint(["12a"], "grammar")
    with pytest.raises(ValueError, match="not allowed"):
        CalcExpressionConstraint(["6"], "grammar").advance(CALC_CLOSE_TOKEN_ID)
    assert set(CONSTRAINT_MODES) == {"numbers", "grammar", "grammar_once"}
    assert list(EXPRESSION_TOKEN_IDS) == sorted(EXPRESSION_TOKEN_IDS) and len(EXPRESSION_TOKEN_IDS) == 18


class _ScriptedModel:
    """Returns logits that prefer a scripted token at each call, with a runner-up."""

    def __init__(self, script: list[tuple[int, int]]) -> None:
        self.script = script
        self.calls = 0

    def forward(self, token_ids):
        first, second = self.script[self.calls]
        self.calls += 1
        logits = np.zeros(1024, dtype=np.int32)
        logits[first] = 100
        logits[second] = 50
        return logits


class _DigitTokenizer:
    def decode(self, token_ids):
        return "".join(CHARACTER_BY_TOKEN_ID[token_id] for token_id in token_ids)

    def encode(self, text, out_type=int):
        return [SPACE_TOKEN_ID, *tokens(text)]


def test_runtime_constraint_repairs_a_scripted_copy_error_and_injects_the_training_sequence():
    six, seven, star = TOKEN_ID_BY_CHARACTER["6"], TOKEN_ID_BY_CHARACTER["7"], STAR_TOKEN_ID
    prompt = [SPACE_TOKEN_ID, 8, SPACE_TOKEN_ID, 3, six, SPACE_TOKEN_ID, star, SPACE_TOKEN_ID, seven, SPACE_TOKEN_ID, 4]
    # The model wants 6 6 * 7 7 </calc>; the runner-up at each wrong step is the right token.
    script = [(6, 5), (six, 5), (six, star), (seven, 5), (seven, CALC_CLOSE_TOKEN_ID), (5, 5)]

    unconstrained = generate_chat_reply(_ScriptedModel([(6, 5), (six, 5), (six, 5), (star, 5), (seven, 5),
                                                        (seven, 5), (CALC_CLOSE_TOKEN_ID, 5), (5, 5)]),
                                        prompt, _DigitTokenizer(), calc_constraint_mode=None)
    assert unconstrained.injections[0]["expression"] == "66*77"

    repaired = generate_chat_reply(_ScriptedModel(script), prompt, _DigitTokenizer(),
                                   calc_constraint_mode="grammar", keep_result_leading_space=True)
    assert repaired.injections[0]["expression"] == "6*7"
    assert repaired.injections[0]["injected_token_ids"] == [SPACE_TOKEN_ID, *tokens("42")]
    assert repaired.injections[0]["dropped_leading_token_929"] is False
    assert repaired.ended
    constrained_steps = [step for step in repaired.model_step_logit_hashes if "constrained_candidate_count" in step]
    assert len(constrained_steps) == 4 and all(step["constrained_candidate_count"] > 0 for step in constrained_steps)
    assert all("constrained_candidate_count" not in step for step in unconstrained.model_step_logit_hashes)


@pytest.mark.skipif(not TOKENIZER_PATH.is_file(), reason="tok_v1 is a gitignored asset")
def test_token_ids_and_segment_encoding_match_tok_v1():
    import sentencepiece as spm

    processor = spm.SentencePieceProcessor(model_file=str(TOKENIZER_PATH))
    for character, token_id in TOKEN_ID_BY_CHARACTER.items():
        assert processor.id_to_piece(token_id) == character
    assert processor.id_to_piece(CALC_CLOSE_TOKEN_ID) == "</calc>"
    pieces_with_expression_characters = [
        token_id for token_id in range(10, 1024)
        if any(character in "0123456789+-*/%()" for character in processor.id_to_piece(token_id))
    ]
    assert sorted(pieces_with_expression_characters) == sorted(TOKEN_ID_BY_CHARACTER.values())
    segments = ["<ste>", "<user>what is 81 plus 81", "<bot>"]
    assert encode_prompt_segments(processor, segments) == [929, 8, 929, 3, 943, 74, 171, 929, 984, 985, 155, 257,
                                                           929, 984, 985, 929, 4]
