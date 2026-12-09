"""F83 neighborhood generator: verified variants of one failing row [host].

For a failing row (user text plus gold calc expression), this module proposes variants of five kinds:
  digit_change               one numeric literal replaced by a nearby value with the same digit count
  digit_length_plus_one      one numeric literal gets one more digit
  digit_length_minus_one     one numeric literal loses its last digit
  swap_commutative_operands  "a+b" or "a*b" becomes "b+a" or "b*a" (only for + and *)
  phrasing_change            one fixed phrase in the user text is rewritten; the expression is unchanged

Every candidate is evaluated with reference/stage3_calc_evaluator.py. A candidate is rejected (and recorded with its
reason) when the evaluator raises a syntax or range error, which covers ERR, overflow and division by zero. A
candidate that cannot be built from the row (for example the literal is not in the prompt text) is skipped and not
recorded. Every accepted variant keeps its lineage: the parent row id and the transformation type.

The generator is deterministic: the same row always produces the same variants in the same order. Same-length
digit changes preserve literal width with zero-padding; explicit length-plus/minus transformations change width by
exactly one. The evaluator decides whether a resulting expression is in range.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from reference.stage3_calc_evaluator import CalcRangeError, CalcSyntaxError, evaluate_expression

TRANSFORMATION_DIGIT_CHANGE = "digit_change"
TRANSFORMATION_DIGIT_LENGTH_PLUS_ONE = "digit_length_plus_one"
TRANSFORMATION_DIGIT_LENGTH_MINUS_ONE = "digit_length_minus_one"
TRANSFORMATION_SWAP_COMMUTATIVE_OPERANDS = "swap_commutative_operands"
TRANSFORMATION_PHRASING_CHANGE = "phrasing_change"

PHRASING_REWRITES = (
    ("how many now", "what is the new total"),
    ("how many each", "how much does each one get"),
    ("how many", "what is the number"),
    ("i have", "i currently have"),
    ("get", "receive"),
)

_NUMBER_PATTERN = re.compile(r"\d+")
_COMMUTATIVE_PAIR_PATTERN = re.compile(r"^\s*(\d+)\s*([+*])\s*(\d+)\s*$")
_SAME_LENGTH_OFFSETS = (1, -1, 2, -2, 3)


@dataclass(frozen=True)
class FailingRow:
    row_id: str
    user_text: str
    calc_expression: str


@dataclass(frozen=True)
class NeighborhoodVariant:
    row_id: str
    user_text: str
    calc_expression: str
    answer_text: str
    lineage_parent_row_id: str
    lineage_transformation_type: str


@dataclass(frozen=True)
class RejectedVariantCandidate:
    parent_row_id: str
    transformation_type: str
    user_text: str
    calc_expression: str
    reason: str


@dataclass(frozen=True)
class NeighborhoodResult:
    accepted: tuple[NeighborhoodVariant, ...]
    rejected: tuple[RejectedVariantCandidate, ...]


class _NotApplicable(Exception):
    """The transformation cannot be built from this row. The candidate is skipped, not recorded."""


class _Rejected(Exception):
    """The candidate was built but failed verification. The candidate is recorded with the reason."""


def _verified_answer_text(calc_expression: str) -> str:
    try:
        return str(evaluate_expression(calc_expression))
    except (CalcSyntaxError, CalcRangeError) as error:
        raise _Rejected(f"{type(error).__name__}: {error}") from error


def _replace_nth_literal_in_expression(calc_expression: str, literal_index: int, new_literal: str) -> str:
    match = list(_NUMBER_PATTERN.finditer(calc_expression))[literal_index]
    return calc_expression[: match.start()] + new_literal + calc_expression[match.end() :]


def _replace_first_whole_number_in_text(user_text: str, old_literal: str, new_literal: str) -> str:
    pattern = re.compile(rf"(?<!\d){re.escape(old_literal)}(?!\d)")
    match = pattern.search(user_text)
    if match is None:
        raise _NotApplicable(f"literal {old_literal} is not in the prompt text")
    return user_text[: match.start()] + new_literal + user_text[match.end() :]


def _same_length_alternative(old_literal: str) -> str:
    digit_count = len(old_literal)
    old_value = int(old_literal)
    lowest_value = 0
    highest_value = 10**digit_count - 1
    for offset in _SAME_LENGTH_OFFSETS:
        candidate_value = old_value + offset
        if lowest_value <= candidate_value <= highest_value and candidate_value != old_value:
            return str(candidate_value).zfill(digit_count)
    raise _NotApplicable("no same-length alternative value")


def _digit_candidates(row: FailingRow) -> list[tuple[str, str, str]]:
    candidates: list[tuple[str, str, str]] = []
    literals = _NUMBER_PATTERN.findall(row.calc_expression)
    for literal_index, old_literal in enumerate(literals):
        new_literal_options = []
        try:
            new_literal_options.append((TRANSFORMATION_DIGIT_CHANGE, _same_length_alternative(old_literal)))
        except _NotApplicable:
            pass
        if old_literal != "0":
            new_literal_options.append((TRANSFORMATION_DIGIT_LENGTH_PLUS_ONE, old_literal + "7"))
        if len(old_literal) >= 2:
            new_literal_options.append((TRANSFORMATION_DIGIT_LENGTH_MINUS_ONE, old_literal[:-1]))
        for transformation_type, new_literal in new_literal_options:
            try:
                new_user_text = _replace_first_whole_number_in_text(row.user_text, old_literal, new_literal)
            except _NotApplicable:
                continue
            new_expression = _replace_nth_literal_in_expression(row.calc_expression, literal_index, new_literal)
            candidates.append((transformation_type, new_user_text, new_expression))
    return candidates


def _swap_candidates(row: FailingRow) -> list[tuple[str, str, str]]:
    pair_match = _COMMUTATIVE_PAIR_PATTERN.match(row.calc_expression)
    if pair_match is None:
        return []
    left_literal, operator, right_literal = pair_match.groups()
    if left_literal == right_literal:
        return []
    user_numbers = list(re.finditer(r"(?<!\d)\d+(?!\d)", row.user_text))
    left_position = next((m for m in user_numbers if m.group(0) == left_literal), None)
    right_position = next(
        (
            m
            for m in user_numbers
            if m.group(0) == right_literal and left_position is not None and m is not left_position
        ),
        None,
    )
    if left_position is None or right_position is None:
        return []
    first, second = sorted((left_position, right_position), key=lambda m: m.start())
    # Exchange the two number spans in the prompt text, keeping every other character in place.
    swapped_user_text = (
        row.user_text[: first.start()]
        + second.group(0)
        + row.user_text[first.end() : second.start()]
        + first.group(0)
        + row.user_text[second.end() :]
    )
    swapped_expression = f"{right_literal}{operator}{left_literal}"
    return [(TRANSFORMATION_SWAP_COMMUTATIVE_OPERANDS, swapped_user_text, swapped_expression)]


def _phrasing_candidates(row: FailingRow) -> list[tuple[str, str, str]]:
    candidates: list[tuple[str, str, str]] = []
    for old_phrase, new_phrase in PHRASING_REWRITES:
        pattern = re.compile(rf"\b{re.escape(old_phrase)}\b", re.IGNORECASE)
        if pattern.search(row.user_text) is None:
            continue
        rewritten_text = pattern.sub(new_phrase, row.user_text, count=1)
        candidates.append((TRANSFORMATION_PHRASING_CHANGE, rewritten_text, row.calc_expression))
    return candidates


def generate_verified_neighborhood(failing_row: FailingRow, maximum_variants: int = 10) -> NeighborhoodResult:
    if not isinstance(maximum_variants, int) or maximum_variants < 1:
        raise ValueError(f"maximum_variants must be a positive integer, got {maximum_variants!r}")
    if not failing_row.user_text.strip() or not failing_row.calc_expression.strip():
        raise ValueError(f"failing row {failing_row.row_id!r} needs user text and a calc expression")
    try:
        _verified_answer_text(failing_row.calc_expression)
    except _Rejected as error:
        raise ValueError(f"failing row {failing_row.row_id!r} does not verify: {error}") from error

    seen_keys = {(failing_row.user_text, failing_row.calc_expression)}
    accepted: list[NeighborhoodVariant] = []
    rejected: list[RejectedVariantCandidate] = []
    candidate_sequence = (
        _digit_candidates(failing_row) + _swap_candidates(failing_row) + _phrasing_candidates(failing_row)
    )
    for transformation_type, candidate_user_text, candidate_expression in candidate_sequence:
        if len(accepted) >= maximum_variants:
            break
        if (candidate_user_text, candidate_expression) in seen_keys:
            continue
        seen_keys.add((candidate_user_text, candidate_expression))
        try:
            answer_text = _verified_answer_text(candidate_expression)
        except _Rejected as error:
            rejected.append(
                RejectedVariantCandidate(
                    parent_row_id=failing_row.row_id,
                    transformation_type=transformation_type,
                    user_text=candidate_user_text,
                    calc_expression=candidate_expression,
                    reason=str(error),
                )
            )
            continue
        accepted.append(
            NeighborhoodVariant(
                row_id=f"{failing_row.row_id}.v{len(accepted) + 1:02d}",
                user_text=candidate_user_text,
                calc_expression=candidate_expression,
                answer_text=answer_text,
                lineage_parent_row_id=failing_row.row_id,
                lineage_transformation_type=transformation_type,
            )
        )
    return NeighborhoodResult(accepted=tuple(accepted), rejected=tuple(rejected))


def to_training_row(variant: NeighborhoodVariant) -> dict:
    return {
        "row_id": variant.row_id,
        "turns": [
            {"role": "user", "text": variant.user_text},
            {"role": "bot", "text": f"<calc>{variant.calc_expression}</calc>{variant.answer_text}"},
        ],
        "lineage": {
            "parent_row_id": variant.lineage_parent_row_id,
            "transformation_type": variant.lineage_transformation_type,
        },
    }
