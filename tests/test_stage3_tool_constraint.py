"""[host-int] Decode constraint for v1 tool spans, on the real tok_v1 pieces."""
from pathlib import Path

import pytest

from reference.stage3_calc_constraint import CALC_CLOSE_TOKEN_ID
from reference.stage3_tool_constraint import (
    TOOL_CONSTANT_NUMBERS,
    ToolSpanConstraint,
    collect_context_number_literals,
    load_tok_v1_pieces,
    piece_text,
    span_text_is_accepted,
)
from reference.stage3_tools import run_tool_span

VOCAB_PATH = Path(__file__).resolve().parents[1] / "datasets/stage3_tok_v1/tok_v1.vocab"
PROMPT = "a number doubled plus 5 is 17. two numbers add to 30 and differ by 4. area 40, width 1.75"


def numbers(context=PROMPT):
    return (*collect_context_number_literals(context), *TOOL_CONSTANT_NUMBERS)


@pytest.mark.parametrize("span", [
    "solve 2*x+5=17", " solve 2*x+5=17", "solve x+y=30;x-y=4", "solve x*(x+3)=40", "3+4", "-5", "17/0.5",
    "sqrt(17)", "round(1.75,1)", "gcd(30,40)", "expand (x+5)*(x-17)", "fac x^2-17", "solve x^2=2",
    "pi*1.75^2", "solve 2*x=1.75", "solve x+y+z=30;x-y=4;z=5",
])
def test_valid_spans_are_accepted(span):
    assert span_text_is_accepted(span, numbers())
    assert run_tool_span(span).code != "SYNTAX"


@pytest.mark.parametrize("span", [
    "solve 2*x+5=18",          # 18 is not in the context or the constants
    "solve 2*x++5=17",         # two consecutive operators
    "solve  2*x=17",           # second space
    "x+5",                     # variables are not allowed in calc
    "solve x=5=17",            # two '=' in one equation
    "solve x+y=30;x-y",        # second equation without '='
    "round(17,2,3)",           # arity
    "--5",                     # two unary minus signs
    "solve x+y=1;x=2;y=3;x=4",  # more than 3 equations
    "expand (x+5)=17",         # '=' outside solve
    "solve",                   # keyword only
    "sqrt",                    # function without call
    "(((((5)))))",             # bracket depth above 4
    "1.7",                     # complete literal must be an allowed number
])
def test_invalid_spans_are_rejected(span):
    assert not span_text_is_accepted(span, numbers())


def test_context_number_literals():
    assert collect_context_number_literals("width 1.75 and 12 or 1234567890") == ["1.75", "1", "75", "12"]


@pytest.fixture(scope="module")
def pieces():
    return load_tok_v1_pieces(VOCAB_PATH)


def test_vocab_ids_match_tokenizer_layout(pieces):
    assert len(pieces) == 1024
    assert pieces[CALC_CLOSE_TOKEN_ID] == "</calc>"
    assert pieces[962] == "x" and pieces[1006] == "=" and pieces[1017] == "^" and pieces[990] == ";"


def _greedy_tokens(text, pieces, allowed_ids):
    """Longest-match segmentation over the allowed pieces (a stand-in for SentencePiece in this test)."""
    by_text = {}
    for token_id in allowed_ids:
        if token_id != CALC_CLOSE_TOKEN_ID:
            by_text.setdefault(piece_text(pieces[token_id]), token_id)
    ids, offset = [], 0
    while offset < len(text):
        for length in range(len(text) - offset, 0, -1):
            token_id = by_text.get(text[offset:offset + length])
            if token_id is not None:
                ids.append(token_id)
                offset += length
                break
        else:
            raise AssertionError(f"no piece for {text[offset:]!r}")
    return ids


@pytest.mark.parametrize("span", [" solve 2*x+5=17", "solve x+y=30;x-y=4", "expand (x+5)*(x-17)", "sqrt(17)/2"])
def test_token_walk_accepts_valid_span(pieces, span):
    constraint = ToolSpanConstraint(PROMPT, pieces)
    for token_id in _greedy_tokens(span, pieces, constraint.candidate_token_ids):
        assert token_id in constraint.allowed_token_ids()
        constraint.advance(token_id)
    assert constraint.text == span
    assert CALC_CLOSE_TOKEN_ID in constraint.allowed_token_ids()


def test_token_level_blocks_unlisted_number_and_early_close(pieces):
    constraint = ToolSpanConstraint(PROMPT, pieces)
    for token_id in _greedy_tokens("solve 2*x+5=1", pieces, constraint.candidate_token_ids):
        constraint.advance(token_id)
    allowed_text = {piece_text(pieces[t]) for t in constraint.allowed_token_ids() if t != CALC_CLOSE_TOKEN_ID}
    assert "7" in allowed_text          # 17 is in the prompt
    assert "8" not in allowed_text      # 18 is not
    assert "0" in allowed_text          # 10 is a constant
    assert CALC_CLOSE_TOKEN_ID in constraint.allowed_token_ids()  # 1 is itself a constant
    with pytest.raises(ValueError):
        constraint.advance(pieces.index("8"))


def test_candidates_are_ascending_and_exclude_special_tokens(pieces):
    constraint = ToolSpanConstraint(PROMPT, pieces)
    ids = constraint.candidate_token_ids
    assert list(ids) == sorted(ids)
    assert all(token_id == CALC_CLOSE_TOKEN_ID or token_id >= 10 for token_id in ids)


# ---- merged from experiment S3-TC01: context-gated unit constants and number extension ---------------------------------

from reference.stage3_tool_constraint import (
    EXTENSION_BONUS,
    allowed_numbers_for_context,
    triggered_unit_constants,
)


def _token_for(pieces, text):
    return next(i for i in range(len(pieces)) if i != CALC_CLOSE_TOKEN_ID and piece_text(pieces[i]) == text)


def _drive(constraint, pieces, text, logits_for):
    for ch in text:
        constraint.advance(_token_for(pieces, ch))
    return constraint.select_token(logits_for)


@pytest.mark.parametrize("context,constant", [
    ("convert 96 inches to feet", "12"), ("how many seconds in 4 minutes", "60"), ("how many hours in 3 days", "24"),
    ("how many days in 2 years", "365"), ("convert 2 miles to feet", "5280"), ("convert 3500 meters to kilometers", "1000"),
    ("convert 250 centimeters to meters", "100"), ("convert 48 ounces to pounds", "16"), ("how many hours in 2 weeks", "168"),
])
def test_unit_constant_unlocked_only_by_unit_words(context, constant):
    assert constant in triggered_unit_constants(context)
    assert constant in allowed_numbers_for_context(context)


@pytest.mark.parametrize("context", ["a number doubled plus 5 is 17", "hi there", "two numbers add to 30"])
def test_unit_constants_not_allowed_without_unit_words(context):
    allowed = allowed_numbers_for_context(context)
    assert not {"12", "60", "24", "365", "5280", "1000", "100", "16"} & set(allowed)
    assert {"0", "1", "5", "10", "0.5"} <= set(allowed)


def test_prefix_extension_prefers_32_over_3(pieces):
    context = "what is 8 times 32"
    constraint = ToolSpanConstraint(context, pieces)
    logits = [-10.0] * len(pieces)
    for token_id in constraint.allowed_token_ids():
        logits[token_id] = 1.0
    logits[CALC_CLOSE_TOKEN_ID] = 3.0  # the model wants to stop after 8*3
    chosen = _drive(constraint, pieces, "8*3", logits)
    assert piece_text(pieces[chosen]) == "2"


def test_exponent_is_not_extended(pieces):
    context = "x squared where x is 32"
    constraint = ToolSpanConstraint(context, pieces)
    logits = [-10.0] * len(pieces)
    for token_id in constraint.allowed_token_ids():
        logits[token_id] = 1.0
    logits[CALC_CLOSE_TOKEN_ID] = 3.0
    assert _drive(constraint, pieces, "32^3", logits) == CALC_CLOSE_TOKEN_ID


def test_plain_argmax_when_no_extension_target(pieces):
    constraint = ToolSpanConstraint("what is 5 plus 7", pieces)
    logits = [-10.0] * len(pieces)
    for token_id in constraint.allowed_token_ids():
        logits[token_id] = 1.0
    logits[_token_for(pieces, "+")] = 2.0
    assert piece_text(pieces[_drive(constraint, pieces, "5", logits)]) == "+"


def test_extension_bonus_is_documented_as_untuned():
    import reference.stage3_tool_constraint as module
    assert EXTENSION_BONUS == 6.0 and "Retune" in module.__doc__


@pytest.mark.parametrize("span", ["int x^2", "int x^2,0,3", "int 3*x^2+2*x,1,4", "int 5"])
def test_integrate_spans_accepted(span):
    assert span_text_is_accepted(span, numbers(span + " 0 1 2 3 4 5"))


@pytest.mark.parametrize("span", ["int x^2,0", "int x^2,0,3,4", "int x^2,0,x", "int ,1,2", "int"])
def test_integrate_spans_rejected(span):
    assert not span_text_is_accepted(span, numbers(span + " 0 1 2 3 4 5"))
