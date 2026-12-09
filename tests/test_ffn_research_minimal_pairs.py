"""R05 minimal-pair generator: hand-checked toy pairs, determinism, refusals, and protected-row guard.

Expected values are computed by hand (in comments) or by a brute-force check that does not reuse the generator.
"""

from __future__ import annotations

import pytest

from tools.ffn_observatory.research import minimal_pairs as mp
from tools.ffn_observatory.research.minimal_pairs import (
    DIGIT_INSERTION,
    DIGIT_REMOVAL,
    DIGIT_SUBSTITUTION,
    OPERATOR_SUBSTITUTION,
    TRAILING_ZERO,
    GeneratorInputRefused,
    SourceRow,
    edit_matches_declared_transformation,
    generate_minimal_pairs,
    generator_version_hash,
    protected_fingerprints_from_rows,
    row_content_fingerprint,
)

ALL_IDS = mp.ALL_TRANSFORMATION_IDS


def _row(row_id: str, text: str, expression: str, role: str = "selection") -> SourceRow:
    return SourceRow(row_id=row_id, user_text=text, calc_expression=expression, split_role=role)


def _single(batch, transformation_id):
    return [pair for pair in batch.pairs if pair.transformation_id == transformation_id]


def _brute_force_one_char_insertions(literal: str) -> set[str]:
    """All strings of length len+1 that contain `literal` after deleting one character, canonical only."""
    alphabet = "0123456789"
    found = set()
    for position in range(len(literal) + 1):
        for digit in alphabet:
            candidate = literal[:position] + digit + literal[position:]
            if (candidate == "0" or not candidate.startswith("0")) and len(candidate) <= 7:
                found.add(candidate)
    return found


# ---------------------------------------------------------------------------------------------------------------------
# Hand-checked toy pairs, one group per transformation
# ---------------------------------------------------------------------------------------------------------------------


def test_digit_insertion_into_single_digit_five_gives_eighteen_distinct_literals() -> None:
    # Left insertions: 15,25,...,95 (nine, zero leading is not canonical). Right insertions: 50..59 (ten).
    # The value 55 appears in both lists, so 9 + 10 - 1 = 18 distinct results.
    batch = generate_minimal_pairs(
        [_row("toy-ins", "I have 5 apples.", "5")],
        seed=3,
        transformation_ids=[DIGIT_INSERTION],
        pairs_per_transformation=100,
    )
    factors = {pair.pair_factor for pair in batch.pairs}
    assert len(factors) == 18
    assert factors == _brute_force_one_char_insertions("5")
    assert "55" in factors and "05" not in factors


def test_digit_removal_from_120_gives_exactly_20_10_12() -> None:
    # Remove index 0 -> "20", index 1 -> "10", index 2 -> "12". All canonical, all distinct.
    batch = generate_minimal_pairs(
        [_row("toy-rem", "I have 120 apples.", "120")],
        seed=0,
        transformation_ids=[DIGIT_REMOVAL],
        pairs_per_transformation=100,
    )
    assert {pair.pair_factor for pair in batch.pairs} == {"20", "10", "12"}


def test_digit_removal_from_100_keeps_only_the_canonical_result() -> None:
    # Remove index 0 -> "00" (leading zero, excluded by policy); index 1 -> "10"; index 2 -> "10" (duplicate, removed).
    batch = generate_minimal_pairs(
        [_row("toy-rem0", "I have 100 apples.", "100")],
        seed=0,
        transformation_ids=[DIGIT_REMOVAL],
        pairs_per_transformation=100,
    )
    assert {pair.pair_factor for pair in batch.pairs} == {"10"}


def test_trailing_zero_appends_one_zero_and_zero_itself_is_refused_as_inapplicable() -> None:
    batch = generate_minimal_pairs(
        [_row("toy-tz", "I have 5 apples.", "5")], seed=0, transformation_ids=[TRAILING_ZERO]
    )
    assert [pair.pair_factor for pair in batch.pairs] == ["50"]
    assert batch.pairs[0].user_text == "I have 50 apples."

    zero_batch = generate_minimal_pairs(
        [_row("toy-tz0", "I have 0 apples.", "0")], seed=0, transformation_ids=[TRAILING_ZERO]
    )
    assert zero_batch.pairs == ()
    (refusal,) = zero_batch.refusals
    assert refusal.kind == mp.REFUSAL_INAPPLICABLE
    assert "no canonical trailing_zero" in refusal.reason


def test_digit_substitution_into_12_gives_seventeen_candidates_each_changing_one_position() -> None:
    # Position 0 (old digit 1): 2..9 -> 22,32,...,92 (eight; "02" is not canonical).
    # Position 1 (old digit 2): 0,1,3..9 -> 10,11,13,...,19 (nine).
    batch = generate_minimal_pairs(
        [_row("toy-sub", "I have 12 apples.", "12")],
        seed=5,
        transformation_ids=[DIGIT_SUBSTITUTION],
        pairs_per_transformation=100,
    )
    factors = {pair.pair_factor for pair in batch.pairs}
    assert len(factors) == 17
    assert "22" in factors and "10" in factors and "12" not in factors
    for factor in factors:
        assert sum(a != b for a, b in zip("12", factor, strict=True)) == 1


def test_operator_substitution_gives_three_pairs_and_division_by_zero_is_refused_not_answered() -> None:
    # Expression 12+0 with the cue "plus". Replacements: "-" -> 12, "*" -> 0, "/" -> division by zero.
    batch = generate_minimal_pairs(
        [_row("toy-op", "I have 12 plus 0 apples.", "12+0")],
        seed=0,
        transformation_ids=[OPERATOR_SUBSTITUTION],
        pairs_per_transformation=100,
    )
    answers = {pair.pair_factor: pair.answer_text for pair in batch.pairs}
    assert answers == {"-": "12", "*": "0"}
    assert {pair.calc_expression for pair in batch.pairs} == {"12-0", "12*0"}
    assert {pair.user_text for pair in batch.pairs} == {"I have 12 minus 0 apples.", "I have 12 times 0 apples."}
    (refusal,) = batch.refusals
    assert refusal.kind == mp.REFUSAL_EVALUATOR_REJECTED
    assert "division by zero" in refusal.reason
    assert all(pair.calc_expression != "12/0" for pair in batch.pairs)


def test_operator_substitution_is_inapplicable_without_a_cue_word_and_the_refusal_says_why() -> None:
    batch = generate_minimal_pairs(
        [_row("toy-nocue", "12 and 5 together", "12+5")], seed=0, transformation_ids=[OPERATOR_SUBSTITUTION]
    )
    assert batch.pairs == ()
    (refusal,) = batch.refusals
    assert refusal.kind == mp.REFUSAL_INAPPLICABLE
    assert "'plus' does not occur" in refusal.reason


def test_pair_text_equals_parent_text_with_only_the_changed_span_replaced() -> None:
    parent = _row("toy-span", "i have 48 apples and get 78 more. how many now", "48+78")
    batch = generate_minimal_pairs(
        [parent], seed=9, transformation_ids=[DIGIT_SUBSTITUTION, DIGIT_INSERTION], pairs_per_transformation=4
    )
    assert batch.pairs
    for pair in batch.pairs:
        start, end = pair.parent_user_text_span
        assert parent.user_text[:start] + pair.pair_factor + parent.user_text[end:] == pair.user_text
        new_start, new_end = pair.pair_user_text_span
        assert pair.user_text[new_start:new_end] == pair.pair_factor
        assert edit_matches_declared_transformation(
            pair.transformation_id, parent.calc_expression, pair.calc_expression
        )


# ---------------------------------------------------------------------------------------------------------------------
# Inapplicable and ambiguous rows are reported, not skipped
# ---------------------------------------------------------------------------------------------------------------------


def test_literal_missing_from_text_reports_every_transformation_as_inapplicable() -> None:
    batch = generate_minimal_pairs([_row("toy-missing", "seven apples", "7")], seed=0)
    assert batch.pairs == ()
    assert len(batch.refusals) == len(ALL_IDS)
    assert all(refusal.kind == mp.REFUSAL_INAPPLICABLE for refusal in batch.refusals)
    digit_refusals = [r for r in batch.refusals if r.transformation_id != OPERATOR_SUBSTITUTION]
    assert len(digit_refusals) == 4
    assert all("does not occur in the prompt text" in r.reason for r in digit_refusals)
    (operator_refusal,) = [r for r in batch.refusals if r.transformation_id == OPERATOR_SUBSTITUTION]
    assert "not a single binary operation" in operator_refusal.reason


def test_ambiguous_literal_that_occurs_twice_in_text_is_refused_not_guessed() -> None:
    batch = generate_minimal_pairs(
        [_row("toy-twice", "5 apples and 5 more", "5+5")], seed=0, transformation_ids=[TRAILING_ZERO]
    )
    assert batch.pairs == ()
    assert "occurs 2 times" in batch.refusals[0].reason


def test_refusal_records_parent_identity_and_seed_so_it_can_be_traced() -> None:
    batch = generate_minimal_pairs(
        [_row("toy-trace", "seven apples", "7")], seed=42, transformation_ids=[DIGIT_INSERTION]
    )
    (refusal,) = batch.refusals
    assert (refusal.parent_row_id, refusal.transformation_id, refusal.seed) == ("toy-trace", DIGIT_INSERTION, 42)
    assert refusal.transformation_version == mp.TRANSFORMATION_VERSIONS[DIGIT_INSERTION]


# ---------------------------------------------------------------------------------------------------------------------
# Determinism, lineage and version fields
# ---------------------------------------------------------------------------------------------------------------------


def test_same_seed_reproduces_the_same_pairs_and_different_seeds_select_different_edits() -> None:
    parent = _row("toy-seed", "I have 12345 apples.", "12345")
    first = generate_minimal_pairs([parent], seed=7, transformation_ids=[DIGIT_SUBSTITUTION])
    second = generate_minimal_pairs([parent], seed=7, transformation_ids=[DIGIT_SUBSTITUTION])
    assert first == second
    selected_across_seeds = {
        generate_minimal_pairs([parent], seed=seed, transformation_ids=[DIGIT_SUBSTITUTION]).pairs[0].pair_factor
        for seed in range(1, 11)
    }
    assert len(selected_across_seeds) > 1


def test_every_pair_carries_lineage_version_seed_and_a_generated_role() -> None:
    parent = _row("toy-lineage", "I have 48 apples and get 78 more.", "48+78", role="development")
    batch = generate_minimal_pairs([parent], seed=11)
    assert batch.pairs
    version_hash = generator_version_hash()
    for pair in batch.pairs:
        assert pair.parent_row_id == "toy-lineage"
        assert pair.source_split_role == "development"
        assert pair.split_role == mp.GENERATED_ROLE
        assert pair.seed == 11
        assert pair.generator_version_hash == version_hash
        assert pair.transformation_version == mp.TRANSFORMATION_VERSIONS[pair.transformation_id]
        assert pair.pair_id.startswith("toy-lineage.") and ".s11." in pair.pair_id
        assert pair.gold_answer_source == "calc_evaluator"
        left, right = pair.calc_expression.split("+")
        assert pair.answer_text == str(int(left) + int(right))


def test_generator_version_hash_changes_when_the_declared_rule_table_changes() -> None:
    base = generator_version_hash()
    assert generator_version_hash() == base
    bumped = dict(mp.TRANSFORMATION_VERSIONS, **{DIGIT_REMOVAL: "2"})
    assert generator_version_hash(transformation_versions=bumped) != base
    cue_changed = dict(mp.OPERATOR_CUE_WORDS, **{"*": "multiplied by"})
    assert generator_version_hash(operator_cue_words=cue_changed) != base


def test_source_row_that_does_not_verify_is_refused_with_its_id() -> None:
    with pytest.raises(ValueError, match="does not verify"):
        generate_minimal_pairs([_row("bad-div", "5 apples", "5/0")], seed=0)


# ---------------------------------------------------------------------------------------------------------------------
# Declared-transformation check (independent hand cases)
# ---------------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("transformation_id", "parent", "pair", "expected"),
    [
        (DIGIT_INSERTION, "12", "102", True),
        (DIGIT_INSERTION, "12", "120", True),
        (DIGIT_INSERTION, "12", "22", False),  # a substitution, not an insertion
        (DIGIT_INSERTION, "12", "1234", False),  # two insertions
        (DIGIT_INSERTION, "5+3", "5+31", True),
        (DIGIT_INSERTION, "5+3", "6+31", False),  # two literals changed
        (DIGIT_INSERTION, "5+3", "5-3", False),  # operator changed, not a digit insertion
        (DIGIT_REMOVAL, "120", "20", True),
        (DIGIT_REMOVAL, "120", "12", True),
        (DIGIT_REMOVAL, "120", "21", False),
        (TRAILING_ZERO, "5", "50", True),
        (TRAILING_ZERO, "5", "05", False),
        (DIGIT_SUBSTITUTION, "12", "22", True),
        (DIGIT_SUBSTITUTION, "12", "13", True),
        (DIGIT_SUBSTITUTION, "12", "21", False),  # two positions changed
        (OPERATOR_SUBSTITUTION, "5+3", "5-3", True),
        (OPERATOR_SUBSTITUTION, "5+3", "5-4", False),
        (OPERATOR_SUBSTITUTION, "5+3", "5+3", False),  # no change is not a transformation
    ],
)
def test_declared_transformation_check_accepts_only_the_declared_edit(transformation_id, parent, pair, expected):
    assert edit_matches_declared_transformation(transformation_id, parent, pair) is expected


# ---------------------------------------------------------------------------------------------------------------------
# Input validation and the protected-row guard (synthetic registry fixtures only)
# ---------------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("role", ["training", "probe", "final_eval", "unknown_new_role"])
def test_inputs_from_roles_other_than_selection_or_development_are_refused_for_the_whole_batch(role) -> None:
    rows = [_row("ok-row", "I have 5 apples.", "5", "selection"), _row("bad-row", "I have 6 apples.", "6", role)]
    with pytest.raises(GeneratorInputRefused, match="bad-row") as error:
        generate_minimal_pairs(rows, seed=0)
    assert "I have 6 apples" not in str(error.value)


def test_development_row_whose_content_matches_a_protected_row_is_refused_even_with_wording_noise() -> None:
    protected = [_row("final-001", "I have 48 apples and get 78 more.", "48+78", role="final_eval")]
    fingerprints = protected_fingerprints_from_rows(protected)
    leaked_copy = _row("dev-leak", "  I HAVE 48 apples   and get 78 more.\n", "48 + 78", "development")
    with pytest.raises(GeneratorInputRefused, match="dev-leak.*protected"):
        generate_minimal_pairs([leaked_copy], seed=0, protected_fingerprints=fingerprints)


def test_generated_pair_that_reproduces_protected_content_is_dropped_and_reported() -> None:
    # Digit insertion turns "I have 5 apples." into "I have 15 apples." with expression "15". That exact content is
    # held as a protected final-eval row, so the pair must be refused as protected_match, not returned.
    protected = [_row("final-002", "I have 15 apples.", "15", role="final_eval")]
    fingerprints = protected_fingerprints_from_rows(protected)
    batch = generate_minimal_pairs(
        [_row("dev-5", "I have 5 apples.", "5")],
        seed=0,
        transformation_ids=[DIGIT_INSERTION],
        pairs_per_transformation=100,
        protected_fingerprints=fingerprints,
    )
    assert "15" not in {pair.pair_factor for pair in batch.pairs}
    assert any(refusal.kind == mp.REFUSAL_PROTECTED_MATCH for refusal in batch.refusals)
    assert "50" in {pair.pair_factor for pair in batch.pairs}  # the other canonical insertions still come through


def test_protected_fingerprint_helper_ignores_development_rows() -> None:
    assert protected_fingerprints_from_rows([_row("dev", "I have 5 apples.", "5", "development")]) == frozenset()
    assert len(protected_fingerprints_from_rows([_row("p", "I have 5 apples.", "5", "probe")])) == 1


def test_fingerprint_ignores_case_and_spacing_but_not_numbers() -> None:
    assert row_content_fingerprint("I have  5 APPLES.", "5 + 3") == row_content_fingerprint("i have 5 apples.", "5+3")
    assert row_content_fingerprint("I have 5 apples.", "5+3") != row_content_fingerprint("I have 5 apples.", "5+4")


@pytest.mark.parametrize(
    "kwargs",
    [
        {"seed": "1"},
        {"seed": True},
        {"seed": 0, "pairs_per_transformation": 0},
        {"seed": 0, "transformation_ids": ["digit_teleport"]},
    ],
)
def test_invalid_arguments_fail_fast(kwargs) -> None:
    with pytest.raises((TypeError, ValueError)):
        generate_minimal_pairs([_row("arg", "I have 5 apples.", "5")], **kwargs)


def test_overflowing_candidate_is_rejected_by_the_evaluator_with_a_range_reason_and_never_returned() -> None:
    # 4000000*2 = 8000000 fits in signed 24-bit (max 8388607). Trailing zero on the 2 gives 4000000*20 = 80000000,
    # which is outside the range, so the evaluator must refuse the candidate rather than return an answer.
    batch = generate_minimal_pairs(
        [_row("toy-overflow", "4000000 boxes with 2 apples each.", "4000000*2")],
        seed=0,
        transformation_ids=[TRAILING_ZERO],
    )
    assert batch.pairs == ()
    (refusal,) = batch.refusals
    assert refusal.kind == mp.REFUSAL_EVALUATOR_REJECTED
    assert "CalcRangeError" in refusal.reason
