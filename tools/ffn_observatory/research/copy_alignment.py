"""F63 copy-source aligner: map every digit of a <calc> expression to its prompt number occurrence.

Diagnostic only, host side, no model. The prompt must match one of the approved phrasings in
`probe_split.PHRASINGS`; the expression body is taken from that phrasing and its digit runs are the candidate sources.
Matching is by whole digit run, so 12 never matches a 123 (shared prefixes). Every expression digit run gets one
explicit status:

- copied: exactly one prompt run has the same digits, and no declared constant shares them.
- ambiguous: several prompt runs (or a declared constant that also appears in the prompt) share the digits. Every
  candidate is listed; no single source is chosen.
- constant: not in the prompt, but declared as a known constant by the caller.
- derived: not in the prompt, but equal in magnitude to a +, -, *, or exact / of two different prompt numbers. It
  has no source, ever.
- absent: not in the prompt and not explained by a constant or a derivation.

Character spans use offsets in the original prompt string. An optional caller-supplied token span is recorded for
each prompt digit; spans are never inferred from character offsets.

Sign: a unary minus directly before a digit run is recorded as `negated`. For copied runs, `sign_matches_prompt`
says whether the expression and the prompt agree on it. A binary minus (for example "3 - 5") is not a sign.
Prompts outside the approved phrasings give status `unapproved_template` and no digit alignments.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from tools.ffn_observatory.research.probe_split import PHRASINGS

ALIGNMENT_VERSION = "copy-alignment-v2"
STATUS_ALIGNED = "aligned"
STATUS_UNAPPROVED_TEMPLATE = "unapproved_template"
STATUS_COPIED = "copied"
STATUS_AMBIGUOUS = "ambiguous"
STATUS_CONSTANT = "constant"
STATUS_DERIVED = "derived"
STATUS_ABSENT = "absent"

_DIGIT_RUN = re.compile(r"\d+")
_CALCULATOR_EXPRESSION = re.compile(r"[\d\s+\-*/%()]+")
_WHITESPACE = re.compile(r"\s+")
_UNARY_MINUS_PRECEDERS = frozenset("+-*/%(")
_EXPRESSION_SLOT = "{expression}"


@dataclass(frozen=True)
class DigitRun:
    literal: str
    start_offset: int
    end_offset: int
    negated: bool


@dataclass(frozen=True)
class DigitAlignment:
    expression_literal_index: int
    expression_digit_index: int
    expression_literal: str
    expression_digit: str
    expression_digit_run: str
    expression_start_offset: int
    status: str
    source_prompt_literal_index: int | None
    source_prompt_digit_index: int | None
    candidate_prompt_literal_indices: tuple[int, ...]
    candidate_prompt_run_indices: tuple[int, ...]
    candidate_prompt_digit_indices: tuple[int, ...]
    source_prompt_character_span: tuple[int, int] | None
    candidate_prompt_character_spans: tuple[tuple[int, int], ...]
    source_prompt_digit_span: tuple[int, int] | None
    candidate_prompt_digit_spans: tuple[tuple[int, int], ...]
    source_prompt_token_span: tuple[int, int] | None
    candidate_prompt_token_spans: tuple[tuple[int, int], ...]
    token_span_status: str
    is_declared_constant: bool
    sign_matches_prompt: bool | None


@dataclass(frozen=True)
class CopyAlignment:
    version: str
    status: str
    template_id: str | None
    digits: tuple[DigitAlignment, ...]


def _is_unary_minus_before(text: str, start_offset: int) -> bool:
    index = start_offset - 1
    while index >= 0 and text[index].isspace():
        index -= 1
    if index < 0 or text[index] != "-":
        return False
    before_minus = index - 1
    while before_minus >= 0 and text[before_minus].isspace():
        before_minus -= 1
    return before_minus < 0 or text[before_minus] in _UNARY_MINUS_PRECEDERS


def digit_runs(text: str) -> tuple[DigitRun, ...]:
    """Every digit run in order, with its start offset and whether a unary minus sits directly before it."""
    return tuple(
        DigitRun(match.group(0), match.start(), match.end(), _is_unary_minus_before(text, match.start()))
        for match in _DIGIT_RUN.finditer(text)
    )


def _signed_value(run: DigitRun) -> int:
    return -int(run.literal) if run.negated else int(run.literal)


def _derived_magnitudes(prompt_runs: tuple[DigitRun, ...]) -> frozenset[int]:
    """Magnitudes of + - * and exact / results over every ordered pair of different prompt numbers."""
    magnitudes: set[int] = set()
    for left_index, left in enumerate(prompt_runs):
        for right_index, right in enumerate(prompt_runs):
            if left_index == right_index:
                continue
            left_value, right_value = _signed_value(left), _signed_value(right)
            magnitudes.add(abs(left_value + right_value))
            magnitudes.add(abs(left_value - right_value))
            magnitudes.add(abs(left_value * right_value))
            if right_value != 0 and left_value % right_value == 0:
                magnitudes.add(abs(left_value // right_value))
    return frozenset(magnitudes)


def _match_approved_template(prompt_text: str) -> tuple[str | None, str | None]:
    """(template_id, expression body) for the first approved phrasing that matches, or (None, None)."""
    normalized_prompt = _WHITESPACE.sub(" ", prompt_text).strip()
    for phrasing_index, phrasing in enumerate(PHRASINGS):
        prefix, suffix = phrasing.split(_EXPRESSION_SLOT)
        pattern = re.compile(re.escape(prefix) + r"(?P<expression>.+)" + re.escape(suffix))
        match = pattern.fullmatch(normalized_prompt)
        if match is not None:
            return f"probe-phrasing-{phrasing_index}", match.group("expression").strip()
    return None, None


def align_expression_digits(
    *, expression: str, prompt_text: str, declared_constants: frozenset[str] = frozenset(),
    prompt_token_spans: tuple[tuple[int, int], ...] | None = None,
) -> CopyAlignment:
    """Align every digit run of `expression` to the digit runs of `prompt_text`. Raises ValueError on bad input."""
    if not isinstance(expression, str) or not expression.strip():
        raise ValueError("expression must be a non-empty string")
    if _CALCULATOR_EXPRESSION.fullmatch(expression) is None:
        raise ValueError(f"expression has characters outside the calculator grammar: {expression!r}")
    for constant in declared_constants:
        if not isinstance(constant, str) or not constant.isdigit():
            raise ValueError(f"declared constant must be a digit string, got {constant!r}")
    if prompt_token_spans is not None:
        expected_digits = sum(len(run.literal) for run in digit_runs(prompt_text))
        if len(prompt_token_spans) != expected_digits:
            raise ValueError(f"prompt_token_spans must contain one span per prompt digit ({expected_digits})")
        if any(not isinstance(span, tuple) or len(span) != 2 or span[0] < 0 or span[1] <= span[0]
               for span in prompt_token_spans):
            raise ValueError("each prompt token span must be a non-empty (start, end) tuple")

    template_id, prompt_body = _match_approved_template(prompt_text)
    if template_id is None:
        return CopyAlignment(ALIGNMENT_VERSION, STATUS_UNAPPROVED_TEMPLATE, None, ())

    # Unary signs are interpreted inside the expression body. Numeric-span provenance is mapped back to the original
    # prompt by occurrence order (the approved templates contain no other numeric fields).
    prompt_runs = digit_runs(prompt_body)
    prompt_digit_offsets = tuple(
        (match.start() + digit_index, match.start() + digit_index + 1)
        for match in _DIGIT_RUN.finditer(prompt_text)
        for digit_index in range(len(match.group(0)))
    )
    original_prompt_digit_spans = prompt_digit_offsets
    original_prompt_spans = tuple((match.start(), match.end()) for match in _DIGIT_RUN.finditer(prompt_text))
    derived_magnitudes = _derived_magnitudes(prompt_runs)
    alignments: list[DigitAlignment] = []
    for expression_index, run in enumerate(digit_runs(expression)):
        candidates = tuple(
            index for index, prompt_run in enumerate(prompt_runs) if prompt_run.literal == run.literal
        )
        is_constant = run.literal in declared_constants
        source: int | None = None
        sign_matches: bool | None = None
        if candidates and is_constant:
            status = STATUS_AMBIGUOUS
        elif len(candidates) == 1:
            status = STATUS_COPIED
            source = candidates[0]
            sign_matches = prompt_runs[source].negated == run.negated
        elif len(candidates) > 1:
            status = STATUS_AMBIGUOUS
        elif is_constant:
            status = STATUS_CONSTANT
            candidates = ()
        elif int(run.literal) in derived_magnitudes:
            status = STATUS_DERIVED
        else:
            status = STATUS_ABSENT
        for expression_digit_index, character in enumerate(run.literal):
            digit_candidates = candidates
            candidate_run_indices = tuple(
                sum(len(item.literal) for item in prompt_runs[:index]) + expression_digit_index
                for index in digit_candidates
            )
            candidate_digit_spans = tuple(
                original_prompt_digit_spans[digit_index]
                for digit_index in candidate_run_indices
            )
            candidate_token_spans = tuple(
                prompt_token_spans[digit_index]
                for digit_index in candidate_run_indices
            ) if prompt_token_spans is not None else ()
            alignments.append(DigitAlignment(
                expression_literal_index=expression_index,
                expression_digit_index=expression_digit_index,
                expression_literal=run.literal,
                expression_digit=character,
                expression_digit_run=run.literal,
                expression_start_offset=run.start_offset + expression_digit_index,
                status=status,
                source_prompt_literal_index=digit_candidates[0] if len(digit_candidates) == 1 else None,
                source_prompt_digit_index=(candidate_run_indices[0] if len(digit_candidates) == 1 else None),
                candidate_prompt_literal_indices=digit_candidates,
                candidate_prompt_run_indices=digit_candidates,
                candidate_prompt_digit_indices=candidate_run_indices,
                source_prompt_character_span=(original_prompt_spans[digit_candidates[0]] if len(digit_candidates) == 1 else None),
                candidate_prompt_character_spans=tuple(original_prompt_spans[index] for index in digit_candidates),
                source_prompt_digit_span=(candidate_digit_spans[0] if len(digit_candidates) == 1 else None),
                candidate_prompt_digit_spans=candidate_digit_spans,
                source_prompt_token_span=(candidate_token_spans[0] if len(candidate_token_spans) == 1 else None),
                candidate_prompt_token_spans=candidate_token_spans,
                token_span_status=("available" if prompt_token_spans is not None else "unavailable_no_tokenizer_adapter"),
                is_declared_constant=is_constant,
                sign_matches_prompt=(sign_matches if expression_digit_index == 0 else None),
            ))
    return CopyAlignment(ALIGNMENT_VERSION, STATUS_ALIGNED, template_id, tuple(alignments))
