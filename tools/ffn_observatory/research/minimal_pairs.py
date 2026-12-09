"""R05 minimal-pair generator: seeded, versioned, single-factor edits of development rows [host].

Each accepted pair changes exactly one declared factor of its parent row:
  digit_insertion        one digit inserted into one numeric literal
  digit_removal          one digit removed from one numeric literal (length must stay at least 1)
  trailing_zero          one "0" appended to one numeric literal
  digit_substitution     one digit replaced by a different digit (length unchanged)
  operator_substitution  the single binary operator is replaced; the prompt must carry the matching cue word

Every candidate must satisfy three checks before it is returned:
  1. the independent declared-transformation check (the edit is exactly the declared kind, nothing else moved),
  2. the calc evaluator recomputes the gold answer (overflow, division by zero and bad grammar are refusals),
  3. the content fingerprint is not a protected row (final eval or frozen probe).

Nothing is skipped silently. A transformation that cannot be built from a row is recorded as an "inapplicable"
refusal with its reason, and a built candidate that fails a check is recorded as its own refusal.

Inputs must come from an allowed split role (selection or development). Any other role, and any row whose content
matches a protected row, makes the whole batch fail with GeneratorInputRefused. Mixed batches are not partially
accepted, so a leak cannot hide behind a valid row.

Determinism: the same rows, seed and transformation ids always produce the same pairs in the same order. The seed
selects which candidate edits are materialized, using a per-(row, transformation) random.Random string seed.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass

from reference.stage3_calc_evaluator import (
    MAXIMUM_LITERAL_DIGITS,
    CalcRangeError,
    CalcSyntaxError,
    evaluate_expression,
)

GENERATOR_NAME = "ffn-observatory-r05-minimal-pairs"
GENERATOR_VERSION = "1"

DIGIT_INSERTION = "digit_insertion"
DIGIT_REMOVAL = "digit_removal"
TRAILING_ZERO = "trailing_zero"
DIGIT_SUBSTITUTION = "digit_substitution"
OPERATOR_SUBSTITUTION = "operator_substitution"

TRANSFORMATION_VERSIONS = {
    DIGIT_INSERTION: "1",
    DIGIT_REMOVAL: "1",
    TRAILING_ZERO: "1",
    DIGIT_SUBSTITUTION: "1",
    OPERATOR_SUBSTITUTION: "1",
}
ALL_TRANSFORMATION_IDS = tuple(TRANSFORMATION_VERSIONS)

OPERATOR_CUE_WORDS = {"+": "plus", "-": "minus", "*": "times", "/": "divided by"}
OPERATOR_ORDER = ("+", "-", "*", "/")

ROLE_DEVELOPMENT = "development"
ROLE_SELECTION = "selection"
ROLE_TRAINING = "training"
ROLE_PROBE = "probe"
ROLE_FINAL_EVAL = "final_eval"
GENERATOR_INPUT_ROLES = frozenset({ROLE_DEVELOPMENT, ROLE_SELECTION})
PROTECTED_ROLES = frozenset({ROLE_PROBE, ROLE_FINAL_EVAL})
GENERATED_ROLE = "generated_development"

REFUSAL_INAPPLICABLE = "inapplicable"
REFUSAL_EVALUATOR_REJECTED = "evaluator_rejected"
REFUSAL_DECLARED_VIOLATION = "declared_transformation_violated"
REFUSAL_PROTECTED_MATCH = "protected_match"

DIGITS = "0123456789"
LITERAL_PATTERN = re.compile(r"\d+")
_CANONICAL_LITERAL_PATTERN = re.compile(r"^(0|[1-9][0-9]*)$")
BINARY_EXPRESSION_PATTERN = re.compile(r"^\s*(\d+)\s*([+\-*/])\s*(\d+)\s*$")


@dataclass(frozen=True)
class SourceRow:
    row_id: str
    user_text: str
    calc_expression: str
    split_role: str


@dataclass(frozen=True)
class MinimalPair:
    pair_id: str
    parent_row_id: str
    source_split_role: str
    split_role: str
    transformation_id: str
    transformation_version: str
    generator_version_hash: str
    seed: int
    changed_factor_kind: str
    parent_factor: str
    pair_factor: str
    changed_literal_index: int | None
    parent_user_text: str
    parent_user_text_span: tuple[int, int] | None
    user_text: str
    pair_user_text_span: tuple[int, int]
    parent_calc_expression: str
    calc_expression: str
    answer_text: str
    gold_answer_source: str

    def to_record(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class MinimalPairRefusal:
    parent_row_id: str
    transformation_id: str
    transformation_version: str
    seed: int
    kind: str
    reason: str


@dataclass(frozen=True)
class MinimalPairBatch:
    pairs: tuple[MinimalPair, ...]
    refusals: tuple[MinimalPairRefusal, ...]


class GeneratorInputRefused(PermissionError):
    """A batch contains rows that may not seed generated development data. The message names row ids only."""


@dataclass(frozen=True)
class _Edit:
    changed_factor_kind: str
    changed_literal_index: int | None
    parent_factor: str
    pair_factor: str
    parent_user_text_span: tuple[int, int] | None
    pair_user_text_span: tuple[int, int]
    user_text: str
    calc_expression: str


class _Inapplicable(Exception):
    """The transformation cannot be built from this row or literal. Recorded as a refusal with this reason."""


def row_content_fingerprint(user_text: str, calc_expression: str) -> str:
    """Case, whitespace and spacing insensitive SHA-256 of the row content. Used to catch leaked duplicates."""
    normalized_text = " ".join(user_text.lower().split())
    normalized_expression = "".join(calc_expression.split())
    return hashlib.sha256(f"{normalized_text}\n{normalized_expression}".encode()).hexdigest()


def protected_fingerprints_from_rows(protected_rows: Iterable[SourceRow]) -> frozenset[str]:
    """Fingerprints of rows whose role is protected. Rows with other roles are ignored here by design."""
    return frozenset(
        row_content_fingerprint(row.user_text, row.calc_expression)
        for row in protected_rows
        if row.split_role in PROTECTED_ROLES
    )


def require_generator_inputs_are_development_rows(
    rows: Sequence[SourceRow], protected_fingerprints: frozenset[str]
) -> None:
    refusals = []
    for row in rows:
        if row.split_role not in GENERATOR_INPUT_ROLES:
            refusals.append(f"{row.row_id}: split role {row.split_role!r} may not seed generated data")
        elif row_content_fingerprint(row.user_text, row.calc_expression) in protected_fingerprints:
            refusals.append(f"{row.row_id}: content matches a protected row")
    if refusals:
        raise GeneratorInputRefused("; ".join(refusals))


def generator_version_hash(
    transformation_versions: dict[str, str] | None = None,
    operator_cue_words: dict[str, str] | None = None,
) -> str:
    """Hash of the declared rule table. Any change to a version, cue word or literal limit changes it."""
    payload = {
        "generator": GENERATOR_NAME,
        "generator_version": GENERATOR_VERSION,
        "transformation_versions": dict(sorted((transformation_versions or TRANSFORMATION_VERSIONS).items())),
        "operator_cue_words": dict(sorted((operator_cue_words or OPERATOR_CUE_WORDS).items())),
        "maximum_literal_digits": MAXIMUM_LITERAL_DIGITS,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def _is_canonical_literal(literal: str) -> bool:
    return bool(_CANONICAL_LITERAL_PATTERN.match(literal)) and len(literal) <= MAXIMUM_LITERAL_DIGITS


def _digit_level_candidates(transformation_id: str, literal: str) -> list[str]:
    """New literals for one digit-level edit, in deterministic order, duplicates removed."""
    if transformation_id == DIGIT_INSERTION:
        raw = [literal[:p] + d + literal[p:] for p in range(len(literal) + 1) for d in DIGITS]
    elif transformation_id == DIGIT_REMOVAL:
        raw = [literal[:p] + literal[p + 1 :] for p in range(len(literal))] if len(literal) >= 2 else []
    elif transformation_id == TRAILING_ZERO:
        raw = [literal + "0"]
    elif transformation_id == DIGIT_SUBSTITUTION:
        raw = [literal[:p] + d + literal[p + 1 :] for p in range(len(literal)) for d in DIGITS if d != literal[p]]
    else:
        raise ValueError(f"unknown digit-level transformation {transformation_id!r}")
    return list(dict.fromkeys(candidate for candidate in raw if _is_canonical_literal(candidate)))


def _unique_whole_number_span(user_text: str, literal: str) -> tuple[int, int]:
    spans = [m.span() for m in re.finditer(rf"(?<!\d){re.escape(literal)}(?!\d)", user_text)]
    if not spans:
        raise _Inapplicable(f"literal {literal!r} does not occur in the prompt text")
    if len(spans) > 1:
        raise _Inapplicable(f"literal {literal!r} occurs {len(spans)} times in the prompt text; span is ambiguous")
    return spans[0]


def _digit_level_edits(transformation_id: str, row: SourceRow) -> tuple[list[_Edit], list[str]]:
    edits: list[_Edit] = []
    reasons: list[str] = []
    for literal_index, match in enumerate(LITERAL_PATTERN.finditer(row.calc_expression)):
        literal = match.group(0)
        try:
            text_start, text_end = _unique_whole_number_span(row.user_text, literal)
        except _Inapplicable as error:
            reasons.append(str(error))
            continue
        new_literals = _digit_level_candidates(transformation_id, literal)
        if not new_literals:
            reasons.append(f"no canonical {transformation_id} result for literal {literal!r}")
            continue
        for new_literal in new_literals:
            edits.append(
                _Edit(
                    changed_factor_kind="literal",
                    changed_literal_index=literal_index,
                    parent_factor=literal,
                    pair_factor=new_literal,
                    parent_user_text_span=(text_start, text_end),
                    pair_user_text_span=(text_start, text_start + len(new_literal)),
                    user_text=row.user_text[:text_start] + new_literal + row.user_text[text_end:],
                    calc_expression=row.calc_expression[: match.start()]
                    + new_literal
                    + row.calc_expression[match.end() :],
                )
            )
    return edits, reasons


def _operator_edits(row: SourceRow) -> tuple[list[_Edit], list[str]]:
    binary_match = BINARY_EXPRESSION_PATTERN.match(row.calc_expression)
    if binary_match is None:
        return [], ["expression is not a single binary operation"]
    old_operator = binary_match.group(2)
    operator_span = binary_match.span(2)
    old_cue = OPERATOR_CUE_WORDS[old_operator]
    cue_spans = [m.span() for m in re.finditer(rf"\b{re.escape(old_cue)}\b", row.user_text, flags=re.IGNORECASE)]
    if not cue_spans:
        return [], [f"operator cue {old_cue!r} does not occur in the prompt text"]
    if len(cue_spans) > 1:
        return [], [f"operator cue {old_cue!r} occurs {len(cue_spans)} times; span is ambiguous"]
    cue_start, cue_end = cue_spans[0]
    edits = []
    for new_operator in OPERATOR_ORDER:
        if new_operator == old_operator:
            continue
        new_cue = OPERATOR_CUE_WORDS[new_operator]
        edits.append(
            _Edit(
                changed_factor_kind="operator",
                changed_literal_index=None,
                parent_factor=old_operator,
                pair_factor=new_operator,
                parent_user_text_span=(cue_start, cue_end),
                pair_user_text_span=(cue_start, cue_start + len(new_cue)),
                user_text=row.user_text[:cue_start] + new_cue + row.user_text[cue_end:],
                calc_expression=(
                    row.calc_expression[: operator_span[0]] + new_operator + row.calc_expression[operator_span[1] :]
                ),
            )
        )
    return edits, []


def _enumerate_edits(transformation_id: str, row: SourceRow) -> tuple[list[_Edit], list[str]]:
    if transformation_id == OPERATOR_SUBSTITUTION:
        return _operator_edits(row)
    return _digit_level_edits(transformation_id, row)


def edit_matches_declared_transformation(transformation_id: str, parent_expression: str, pair_expression: str) -> bool:
    """Independent check: the expression differs from the parent by exactly one declared edit and nothing else."""
    if transformation_id == OPERATOR_SUBSTITUTION:
        parent_match = BINARY_EXPRESSION_PATTERN.match(parent_expression)
        pair_match = BINARY_EXPRESSION_PATTERN.match(pair_expression)
        return bool(
            parent_match
            and pair_match
            and parent_match.group(1) == pair_match.group(1)
            and parent_match.group(3) == pair_match.group(3)
            and parent_match.group(2) != pair_match.group(2)
            and pair_match.group(2) in OPERATOR_CUE_WORDS
        )
    if LITERAL_PATTERN.sub("#", parent_expression) != LITERAL_PATTERN.sub("#", pair_expression):
        return False
    parent_literals = LITERAL_PATTERN.findall(parent_expression)
    pair_literals = LITERAL_PATTERN.findall(pair_expression)
    differing = [i for i, (old, new) in enumerate(zip(parent_literals, pair_literals, strict=True)) if old != new]
    if len(differing) != 1:
        return False
    old_literal, new_literal = parent_literals[differing[0]], pair_literals[differing[0]]
    if transformation_id == DIGIT_INSERTION:
        return len(new_literal) == len(old_literal) + 1 and any(
            new_literal[:k] + new_literal[k + 1 :] == old_literal for k in range(len(new_literal))
        )
    if transformation_id == DIGIT_REMOVAL:
        return len(old_literal) == len(new_literal) + 1 and any(
            old_literal[:k] + old_literal[k + 1 :] == new_literal for k in range(len(old_literal))
        )
    if transformation_id == TRAILING_ZERO:
        return new_literal == old_literal + "0"
    if transformation_id == DIGIT_SUBSTITUTION:
        return (
            len(new_literal) == len(old_literal)
            and sum(a != b for a, b in zip(old_literal, new_literal, strict=True)) == 1
        )
    raise ValueError(f"unknown transformation {transformation_id!r}")


def _validate_seed(seed: int) -> None:
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError(f"seed must be an integer, got {seed!r}")


def generate_minimal_pairs(
    rows: Sequence[SourceRow],
    *,
    seed: int,
    transformation_ids: Iterable[str] = ALL_TRANSFORMATION_IDS,
    pairs_per_transformation: int = 1,
    protected_fingerprints: frozenset[str] = frozenset(),
) -> MinimalPairBatch:
    _validate_seed(seed)
    if isinstance(pairs_per_transformation, bool) or not isinstance(pairs_per_transformation, int):
        raise TypeError(f"pairs_per_transformation must be an integer, got {pairs_per_transformation!r}")
    if pairs_per_transformation < 1:
        raise ValueError(f"pairs_per_transformation must be at least 1, got {pairs_per_transformation}")
    selected_ids = tuple(transformation_ids)
    unknown_ids = [tid for tid in selected_ids if tid not in TRANSFORMATION_VERSIONS]
    if unknown_ids:
        raise ValueError(f"unknown transformation ids: {unknown_ids}")
    require_generator_inputs_are_development_rows(rows, frozenset(protected_fingerprints))

    version_hash = generator_version_hash()
    pairs: list[MinimalPair] = []
    refusals: list[MinimalPairRefusal] = []
    for row in rows:
        try:
            evaluate_expression(row.calc_expression)
        except (CalcSyntaxError, CalcRangeError) as error:
            raise ValueError(f"source row {row.row_id!r} does not verify: {error}") from error
        for transformation_id in selected_ids:
            transformation_version = TRANSFORMATION_VERSIONS[transformation_id]
            edits, inapplicable_reasons = _enumerate_edits(transformation_id, row)
            if not edits:
                refusals.append(
                    MinimalPairRefusal(
                        parent_row_id=row.row_id,
                        transformation_id=transformation_id,
                        transformation_version=transformation_version,
                        seed=seed,
                        kind=REFUSAL_INAPPLICABLE,
                        reason="; ".join(inapplicable_reasons) or "no candidate edits",
                    )
                )
                continue
            chooser = random.Random(f"{seed}|{row.row_id}|{transformation_id}|{transformation_version}")
            chosen = chooser.sample(edits, min(pairs_per_transformation, len(edits)))
            for choice_index, edit in enumerate(chosen):
                refusal_kind, refusal_reason = _verify_edit(transformation_id, row, edit, protected_fingerprints)
                if refusal_kind is not None:
                    refusals.append(
                        MinimalPairRefusal(
                            parent_row_id=row.row_id,
                            transformation_id=transformation_id,
                            transformation_version=transformation_version,
                            seed=seed,
                            kind=refusal_kind,
                            reason=refusal_reason,
                        )
                    )
                    continue
                pairs.append(
                    MinimalPair(
                        pair_id=f"{row.row_id}.{transformation_id}.s{seed}.{choice_index + 1:02d}",
                        parent_row_id=row.row_id,
                        source_split_role=row.split_role,
                        split_role=GENERATED_ROLE,
                        transformation_id=transformation_id,
                        transformation_version=transformation_version,
                        generator_version_hash=version_hash,
                        seed=seed,
                        changed_factor_kind=edit.changed_factor_kind,
                        parent_factor=edit.parent_factor,
                        pair_factor=edit.pair_factor,
                        changed_literal_index=edit.changed_literal_index,
                        parent_user_text=row.user_text,
                        parent_user_text_span=edit.parent_user_text_span,
                        user_text=edit.user_text,
                        pair_user_text_span=edit.pair_user_text_span,
                        parent_calc_expression=row.calc_expression,
                        calc_expression=edit.calc_expression,
                        answer_text=str(evaluate_expression(edit.calc_expression)),
                        gold_answer_source="calc_evaluator",
                    )
                )
    return MinimalPairBatch(pairs=tuple(pairs), refusals=tuple(refusals))


def _verify_edit(
    transformation_id: str, row: SourceRow, edit: _Edit, protected_fingerprints: frozenset[str]
) -> tuple[str | None, str]:
    if not edit_matches_declared_transformation(transformation_id, row.calc_expression, edit.calc_expression):
        return REFUSAL_DECLARED_VIOLATION, "edit changes more than the declared factor"
    try:
        evaluate_expression(edit.calc_expression)
    except (CalcSyntaxError, CalcRangeError) as error:
        return REFUSAL_EVALUATOR_REJECTED, f"{type(error).__name__}: {error}"
    if row_content_fingerprint(edit.user_text, edit.calc_expression) in protected_fingerprints:
        return REFUSAL_PROTECTED_MATCH, "generated content matches a protected row"
    return None, ""
