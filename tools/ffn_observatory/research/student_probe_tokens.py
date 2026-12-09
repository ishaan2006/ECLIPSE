"""Token layout of a single-digit probe for D2 and D1: where each prompt digit run and expression digit run sits [host].

A probe side is one user turn and one bot turn, encoded exactly as training encodes chat rows
(`encode_conversation_with_bot_and_calc_mask`), including the leading-space token that every segment adds. The
tokenizer splits digits one per token, so a digit run is a run of consecutive digit tokens. The layout is checked
against the text before it is returned: a mismatch raises ValueError, never a silent shift of positions.

Query convention: the digit at token position p is predicted from the query at p - 1 (as in E038's layer-3 proxy).
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import sentencepiece as spm

from tools.ffn_observatory.research.copy_alignment import STATUS_AMBIGUOUS, STATUS_COPIED, CopyAlignment, digit_runs
from train.stage3_dataset import CALC_CLOSE_ID, CALC_OPEN_ID, encode_conversation_with_bot_and_calc_mask

_DIGIT_CHARACTERS = frozenset("0123456789")
_CALC_EXPRESSION = re.compile(r"<calc>([^<]*)</calc>")


@dataclass(frozen=True)
class DigitRunTokens:
    literal: str
    token_positions: tuple[int, ...]


@dataclass(frozen=True)
class ProbeSideLayout:
    token_ids: tuple[int, ...]
    prompt_runs: tuple[DigitRunTokens, ...]
    expression_runs: tuple[DigitRunTokens, ...]
    prompt_digit_positions: tuple[int, ...]
    expression: str


@dataclass(frozen=True)
class ExpressionDigitQuery:
    expression_run_index: int
    digit_index_within_run: int
    digit_token_position: int
    query_position: int


def _special_token_ids(processor: spm.SentencePieceProcessor) -> tuple[int, int]:
    """(user token id, bot token id). The calc tokens must match the constants the training code uses."""
    if processor.piece_to_id("<calc>") != CALC_OPEN_ID or processor.piece_to_id("</calc>") != CALC_CLOSE_ID:
        raise ValueError("tokenizer calc ids do not match CALC_OPEN_ID and CALC_CLOSE_ID from train/stage3_dataset.py")
    return processor.piece_to_id("<user>"), processor.piece_to_id("<bot>")


def encode_probe_side(*, user_text: str, bot_text: str, processor: spm.SentencePieceProcessor) -> ProbeSideLayout:
    """Encode one probe side and locate its digit runs. The bot text must hold one <calc>EXPRESSION</calc> span."""
    expression_match = _CALC_EXPRESSION.search(bot_text)
    if expression_match is None:
        raise ValueError(f"bot text has no <calc>...</calc> span: {bot_text!r}")
    expression = expression_match.group(1)
    conversation = {
        "style": "normal",
        "category": "probe",
        "turns": [{"role": "user", "text": user_text}, {"role": "bot", "text": bot_text}],
    }
    token_ids = list(encode_conversation_with_bot_and_calc_mask(conversation, processor).token_ids)
    user_id, bot_id = _special_token_ids(processor)
    if token_ids.count(user_id) != 1 or token_ids.count(bot_id) != 1:
        raise ValueError("encoded probe side must contain exactly one <user> and one <bot> token")
    user_position = token_ids.index(user_id)
    bot_position = token_ids.index(bot_id)
    calc_open_position = token_ids.index(CALC_OPEN_ID)
    calc_close_position = token_ids.index(CALC_CLOSE_ID)

    prompt_runs: list[DigitRunTokens] = []
    expression_runs: list[DigitRunTokens] = []
    current: list[int] = []
    for position, token_id in enumerate(token_ids + [None]):
        piece = processor.id_to_piece(token_id) if token_id is not None else ""
        if token_id is not None and len(piece) == 1 and piece in _DIGIT_CHARACTERS:
            current.append(position)
            continue
        if current:
            literal = "".join(processor.id_to_piece(token_ids[index]) for index in current)
            run = DigitRunTokens(literal=literal, token_positions=tuple(current))
            if user_position < current[0] < bot_position:
                prompt_runs.append(run)
            elif calc_open_position < current[0] < calc_close_position:
                expression_runs.append(run)
            current = []
    layout = ProbeSideLayout(
        token_ids=tuple(token_ids),
        prompt_runs=tuple(prompt_runs),
        expression_runs=tuple(expression_runs),
        prompt_digit_positions=tuple(position for run in prompt_runs for position in run.token_positions),
        expression=expression,
    )
    check_layout_against_texts(layout, user_text=user_text)
    return layout


def check_layout_against_texts(layout: ProbeSideLayout, *, user_text: str) -> None:
    """Raise ValueError unless the digit runs found in the tokens equal the digit runs in the text, in order."""
    expected_expression = tuple(run.literal for run in digit_runs(layout.expression))
    found_expression = tuple(run.literal for run in layout.expression_runs)
    if found_expression != expected_expression:
        raise ValueError(f"expression digit runs {found_expression} do not match the text {expected_expression}")
    expected_prompt = tuple(run.literal for run in digit_runs(user_text))
    found_prompt = tuple(run.literal for run in layout.prompt_runs)
    if found_prompt != expected_prompt:
        raise ValueError(f"prompt digit runs {found_prompt} do not match the user text {expected_prompt}")
    for run in layout.expression_runs + layout.prompt_runs:
        if any(position < 0 for position in run.token_positions):
            raise ValueError("digit run has a negative token position")


def expression_digit_queries(layout: ProbeSideLayout) -> tuple[ExpressionDigitQuery, ...]:
    """One query per expression digit token, placed at the position one before the digit."""
    queries: list[ExpressionDigitQuery] = []
    for run_index, run in enumerate(layout.expression_runs):
        for digit_index, position in enumerate(run.token_positions):
            if position < 1:
                raise ValueError("an expression digit cannot be the first token, so it has no query position")
            queries.append(
                ExpressionDigitQuery(
                    expression_run_index=run_index,
                    digit_index_within_run=digit_index,
                    digit_token_position=position,
                    query_position=position - 1,
                )
            )
    return tuple(queries)


def run_level_source_key_sets(
    layout: ProbeSideLayout, alignment: CopyAlignment, queries: tuple[ExpressionDigitQuery, ...]
) -> dict[int, frozenset[int]]:
    """Source key set for each query. Copied or ambiguous runs keep every token of every candidate prompt run.

    Derived, constant and absent runs get an empty set, so O14 counts them without scoring them.
    """
    if len(alignment.digits) != sum(len(run.literal) for run in layout.expression_runs):
        raise ValueError(
            f"alignment has {len(alignment.digits)} digits but the layout has "
            f"{sum(len(run.literal) for run in layout.expression_runs)} expression digits"
        )
    key_sets: dict[int, frozenset[int]] = {}
    for query in queries:
        digit_alignment = next(
            item for item in alignment.digits
            if item.expression_literal_index == query.expression_run_index
            and item.expression_digit_index == query.digit_index_within_run
        )
        if digit_alignment.status not in (STATUS_COPIED, STATUS_AMBIGUOUS):
            key_sets[query.query_position] = frozenset()
            continue
        keys: set[int] = set()
        for candidate_index in digit_alignment.candidate_prompt_literal_indices:
            keys.update(layout.prompt_runs[candidate_index].token_positions)
        key_sets[query.query_position] = frozenset(keys)
    return key_sets
