"""Copy-mechanism tools for D1, D2 and the E046 gate: acceptance tests (written before the implementation).

Covers F63 copy_alignment, O14 attention_view, F65 single_digit_probes and F66 copy_head_scorer. All tests are CPU-only
and use hand-made inputs; no model is run and no eval file is read.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from tools.ffn_observatory.research.attention_view import (
    attention_view_for_digit_queries,
    compare_aligned_attention,
    source_key_sets_for_digit_queries,
)
from tools.ffn_observatory.research.copy_alignment import (
    STATUS_ABSENT,
    STATUS_AMBIGUOUS,
    STATUS_CONSTANT,
    STATUS_COPIED,
    STATUS_DERIVED,
    STATUS_UNAPPROVED_TEMPLATE,
    align_expression_digits,
)
from tools.ffn_observatory.research.copy_head_scorer import (
    POSITIONAL_STATUS_UNAVAILABLE,
    score_copy_heads,
)
from tools.ffn_observatory.research.single_digit_probes import (
    enumerate_single_digit_probe_pairs,
    write_probe_pairs_jsonl,
)

# ---------------------------------------------------------------- F63 copy_alignment


def test_unique_values_copy_from_their_own_prompt_position_when_operands_are_reordered() -> None:
    prompt = "what is 12 * 3"
    alignment = align_expression_digits(expression="3*12", prompt_text=prompt)
    assert alignment.template_id is not None
    by_literal = {digit.expression_literal: digit for digit in alignment.digits}
    assert by_literal["3"].status == STATUS_COPIED
    assert by_literal["3"].source_prompt_literal_index == 1
    assert by_literal["12"].status == STATUS_COPIED
    assert by_literal["12"].source_prompt_literal_index == 0
    assert by_literal["12"].source_prompt_character_span == (prompt.index("12"), prompt.index("12") + 2)
    assert by_literal["12"].source_prompt_token_span is None
    assert by_literal["12"].token_span_status == "unavailable_no_tokenizer_adapter"


def test_shared_prefix_does_not_match_a_longer_prompt_number() -> None:
    alignment = align_expression_digits(expression="12+123", prompt_text="what is 123 + 12")
    by_literal = {digit.expression_literal: digit for digit in alignment.digits}
    assert by_literal["12"].source_prompt_literal_index == 1
    assert by_literal["123"].source_prompt_literal_index == 0


def test_alignment_maps_each_digit_and_optional_token_spans() -> None:
    alignment = align_expression_digits(
        expression="12+12", prompt_text="what is 12 + 12",
        prompt_token_spans=((8, 9), (9, 10), (13, 14), (14, 15)),
    )
    # Each character position maps to its own source character; repeated runs remain ambiguous.
    assert [d.expression_digit_index for d in alignment.digits] == [0, 1, 0, 1]
    assert [d.status for d in alignment.digits] == [STATUS_AMBIGUOUS] * 4
    assert alignment.digits[0].candidate_prompt_digit_spans == ((8, 9), (13, 14))
    assert alignment.digits[1].candidate_prompt_digit_spans == ((9, 10), (14, 15))
    assert alignment.digits[0].candidate_prompt_token_spans == ((8, 9), (13, 14))


def test_reordered_operands_preserve_each_prompt_digit_index() -> None:
    alignment = align_expression_digits(expression="3*12", prompt_text="what is 12 * 3")
    assert [digit.source_prompt_digit_index for digit in alignment.digits] == [2, 0, 1]


def test_attention_pair_comparison_aligns_unchanged_tokens_and_keeps_missing_cells_null() -> None:
    base = np.array([[[1.0, 0.0], [0.25, 0.75]]])
    changed = np.array([[[1.0, 0.0, 0.0], [0.5, 0.5, 0.0], [0.0, 0.0, 1.0]]])
    result = compare_aligned_attention(
        base, changed, base_token_spans=((0, 1), (1, 2)),
        variant_token_spans=((0, 1), (2, 3), (3, 4)),
        base_analysis_sites=(1,), variant_analysis_sites=(2,),
    )
    assert result.cells[(0, 1, 0, 0)] == pytest.approx((0.25, 0.0, -0.25))
    assert result.cells[(0, 1, 1, -1)] is None
    assert result.unmatched_cells == 1


def test_low_attention_label_does_not_claim_low_causal_importance() -> None:
    view = attention_view_for_digit_queries(_uniform_causal_probabilities(1, 2), {1: frozenset({0})})
    assert "not evidence of low causal importance" in view.interpretation_note


def test_repeated_values_are_ambiguous_and_list_every_candidate_without_a_source() -> None:
    alignment = align_expression_digits(expression="7*7", prompt_text="what is 7 * 7")
    for digit in alignment.digits:
        assert digit.status == STATUS_AMBIGUOUS
        assert digit.source_prompt_literal_index is None
        assert digit.candidate_prompt_literal_indices == (0, 1)
        assert len(digit.candidate_prompt_character_spans) == 2
        assert digit.source_prompt_character_span is None


def test_negative_literal_copies_magnitude_and_reports_sign_agreement() -> None:
    same_sign = align_expression_digits(expression="-5+3", prompt_text="what is -5 + 3")
    assert same_sign.digits[0].status == STATUS_COPIED
    assert same_sign.digits[0].source_prompt_literal_index == 0
    assert same_sign.digits[0].sign_matches_prompt is True

    flipped = align_expression_digits(expression="-5+3", prompt_text="what is 5 + 3")
    assert flipped.digits[0].source_prompt_literal_index == 0
    assert flipped.digits[0].sign_matches_prompt is False


def test_binary_minus_in_prompt_is_not_read_as_a_sign() -> None:
    alignment = align_expression_digits(expression="5", prompt_text="what is 3 - 5")
    assert alignment.digits[0].source_prompt_literal_index == 1
    assert alignment.digits[0].sign_matches_prompt is True


def test_derived_literal_is_labelled_derived_and_never_given_a_prompt_source() -> None:
    alignment = align_expression_digits(expression="7", prompt_text="what is 3 + 4")
    digit = alignment.digits[0]
    assert digit.status == STATUS_DERIVED
    assert digit.source_prompt_literal_index is None
    assert digit.candidate_prompt_literal_indices == ()


def test_declared_constant_absent_from_prompt_is_labelled_constant() -> None:
    alignment = align_expression_digits(
        expression="3*100", prompt_text="what is 3 + 4", declared_constants=frozenset({"100"})
    )
    by_literal = {digit.expression_literal: digit for digit in alignment.digits}
    assert by_literal["100"].status == STATUS_CONSTANT
    assert by_literal["100"].source_prompt_literal_index is None
    assert by_literal["3"].status == STATUS_COPIED


def test_declared_constant_that_also_appears_in_prompt_is_ambiguous_and_flagged() -> None:
    alignment = align_expression_digits(
        expression="4", prompt_text="what is 4 + 9", declared_constants=frozenset({"4"})
    )
    digit = alignment.digits[0]
    assert digit.status == STATUS_AMBIGUOUS
    assert digit.is_declared_constant is True
    assert digit.candidate_prompt_literal_indices == (0,)


def test_number_with_no_source_and_no_derivation_is_absent() -> None:
    alignment = align_expression_digits(expression="3+9", prompt_text="what is 3 + 4")
    by_literal = {digit.expression_literal: digit for digit in alignment.digits}
    assert by_literal["9"].status == STATUS_ABSENT
    assert by_literal["9"].source_prompt_literal_index is None


def test_prompt_outside_the_approved_templates_is_not_aligned() -> None:
    alignment = align_expression_digits(expression="3+4", prompt_text="please compute 3 plus 4")
    assert alignment.status == STATUS_UNAPPROVED_TEMPLATE
    assert alignment.template_id is None
    assert alignment.digits == ()


def test_expression_outside_the_grammar_is_rejected_with_a_value_error() -> None:
    with pytest.raises(ValueError):
        align_expression_digits(expression="3 $ 4", prompt_text="what is 3 + 4")


# ---------------------------------------------------------------- O14 attention_view


def _uniform_causal_probabilities(heads: int, length: int) -> np.ndarray:
    probabilities = np.zeros((heads, length, length))
    for query in range(length):
        probabilities[:, query, : query + 1] = 1.0 / (query + 1)
    return probabilities


def test_future_positions_must_have_zero_probability_or_the_view_refuses_the_input() -> None:
    probabilities = _uniform_causal_probabilities(heads=1, length=3)
    probabilities[0, 0, 2] = 0.2
    probabilities[0, 0, 0] = 0.8
    with pytest.raises(ValueError, match="future"):
        attention_view_for_digit_queries(probabilities, {0: frozenset({0})})


def test_rows_that_do_not_sum_to_one_are_refused() -> None:
    probabilities = _uniform_causal_probabilities(heads=1, length=3)
    probabilities[0, 2, 0] = 0.5
    with pytest.raises(ValueError, match="sum"):
        attention_view_for_digit_queries(probabilities, {2: frozenset({0})})


def test_argmax_ties_resolve_to_the_smallest_key_index_and_mass_is_summed_over_sources() -> None:
    probabilities = _uniform_causal_probabilities(heads=1, length=4)
    view = attention_view_for_digit_queries(probabilities, {3: frozenset({0, 2})})
    entry = view.per_head_per_query[0][3]
    assert entry.argmax_key == 0
    assert entry.pointer_hit is True
    assert entry.source_attention_mass == pytest.approx(0.5)


def test_repeated_digit_source_sets_decide_the_hit_not_the_digit_value() -> None:
    probabilities = np.eye(4)[np.newaxis]  # each query attends to itself; row 3 puts all mass on key 3
    right_set = attention_view_for_digit_queries(probabilities, {3: frozenset({1, 3})})
    wrong_set = attention_view_for_digit_queries(probabilities, {3: frozenset({0, 2})})
    assert right_set.per_head_per_query[0][3].pointer_hit is True
    assert right_set.per_head_per_query[0][3].source_attention_mass == pytest.approx(1.0)
    assert wrong_set.per_head_per_query[0][3].pointer_hit is False
    assert wrong_set.per_head_per_query[0][3].source_attention_mass == pytest.approx(0.0)


def test_queries_without_sources_are_counted_not_scored() -> None:
    probabilities = _uniform_causal_probabilities(heads=1, length=3)
    view = attention_view_for_digit_queries(probabilities, {2: frozenset({0}), 1: frozenset()})
    assert view.queries_without_sources == 1
    assert view.pointer_hit_rate_per_head == (1.0,)


def test_source_key_sets_follow_the_alignment_status() -> None:
    alignment = align_expression_digits(expression="7*7+2", prompt_text="what is 7 * 7")
    # One token position per expression digit run, in order: 7, 7, 2.
    query_positions = (10, 12, 14)
    prompt_key_positions = (3, 7)  # token positions of the two prompt digit runs
    key_sets = source_key_sets_for_digit_queries(alignment, query_positions, prompt_key_positions)
    assert key_sets[10] == frozenset({3, 7})  # ambiguous repeated 7: every copy is a candidate
    assert key_sets[12] == frozenset({3, 7})
    assert key_sets[14] == frozenset()  # 2 is absent and no source exists


# ---------------------------------------------------------------- F65 single_digit_probes


def test_every_single_digit_variant_differs_in_exactly_one_digit_and_its_answer_verifies() -> None:
    results = enumerate_single_digit_probe_pairs("3+4")
    accepted = [result for result in results if result.status == "accepted"]
    assert accepted, "expected at least one accepted probe pair"
    for result in accepted:
        record = result.record
        base_expression = record["base"]["expression"]
        variant_expression = record["variant"]["expression"]
        differing = [i for i, (a, b) in enumerate(zip(base_expression, variant_expression, strict=True)) if a != b]
        assert len(differing) == 1
        assert base_expression[differing[0]].isdigit() and variant_expression[differing[0]].isdigit()
        prompt_differences = sum(
            a != b for a, b in zip(record["base"]["user_text"], record["variant"]["user_text"], strict=True)
        )
        assert prompt_differences == 1
        assert record["base"]["gold_answer"] == str(_independent_two_operand_value(base_expression))
        assert record["variant"]["gold_answer"] == str(_independent_two_operand_value(variant_expression))
        assert record["development_only"] is True


def _independent_two_operand_value(expression: str) -> int:
    """Independent check for the test: plain integer arithmetic for two-operand '+', '-', '*' expressions."""
    for operator in "+-*":
        if operator in expression[1:]:
            left, right = expression.split(operator, 1)
            left_value, right_value = int(left), int(right)
            return {"+": left_value + right_value, "-": left_value - right_value, "*": left_value * right_value}[
                operator
            ]
    raise AssertionError(f"unexpected expression {expression!r}")


def test_division_by_zero_variant_is_rejected_with_a_reason() -> None:
    results = enumerate_single_digit_probe_pairs("9/3")
    rejected = [result for result in results if result.status == "rejected"]
    divide_by_zero = [result for result in rejected if "division by zero" in result.reason]
    assert divide_by_zero, "replacing the divisor 3 with 0 must be rejected"
    assert all(result.record is None for result in rejected)


def test_out_of_range_variant_is_rejected_with_a_reason() -> None:
    results = enumerate_single_digit_probe_pairs("1000000*2")
    # 1000000*9 = 9000000 exceeds the signed 24-bit maximum 8388607, so replacing the multiplier 2 with 9 is rejected.
    replaced_with_nine = [
        result
        for result in results
        if result.change == {"run_index": 1, "digit_position": 0, "replacement": "9"}
    ]
    assert len(replaced_with_nine) == 1
    assert replaced_with_nine[0].status == "rejected"
    assert "range" in replaced_with_nine[0].reason
    assert replaced_with_nine[0].record is None


def test_probe_writer_refuses_eval_paths(tmp_path) -> None:
    results = enumerate_single_digit_probe_pairs("3+4")
    records = [result.record for result in results if result.status == "accepted"]
    eval_path = tmp_path / "datasets" / "stage3_chat" / "eval" / "probes.jsonl"
    eval_path.parent.mkdir(parents=True)
    with pytest.raises(ValueError, match="eval"):
        write_probe_pairs_jsonl(records, eval_path)


def test_probe_writer_writes_one_json_object_per_line(tmp_path) -> None:
    results = enumerate_single_digit_probe_pairs("3+4")
    records = [result.record for result in results if result.status == "accepted"]
    output_path = tmp_path / "single_digit_probes.jsonl"
    write_probe_pairs_jsonl(records, output_path)
    lines = output_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == len(records)
    assert json.loads(lines[0])["development_only"] is True


# ---------------------------------------------------------------- F66 copy_head_scorer


def test_identity_head_scores_perfectly_and_a_cyclic_permutation_head_scores_zero() -> None:
    identity = np.eye(3)
    cyclic = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    ov_matrices = np.stack([identity, cyclic])
    report = score_copy_heads(embedding=np.eye(3), unembedding=np.eye(3), ov_matrices=ov_matrices)
    assert report.head_scores[0].self_argmax_rate == pytest.approx(1.0)
    assert report.head_scores[0].diagonal_mean == pytest.approx(1.0)
    assert report.head_scores[1].self_argmax_rate == pytest.approx(0.0)
    assert report.head_scores[1].diagonal_mean == pytest.approx(0.0)
    assert report.ranking == (0, 1)


def test_scaled_identity_scores_its_scale_on_the_diagonal() -> None:
    report = score_copy_heads(
        embedding=np.eye(3), unembedding=np.eye(3), ov_matrices=np.stack([2.0 * np.eye(3)])
    )
    assert report.head_scores[0].diagonal_mean == pytest.approx(2.0)
    assert report.head_scores[0].self_argmax_rate == pytest.approx(1.0)


def test_positional_copy_score_is_reported_unavailable_not_guessed() -> None:
    report = score_copy_heads(embedding=np.eye(2), unembedding=np.eye(2), ov_matrices=np.stack([np.eye(2)]))
    assert report.positional_status == POSITIONAL_STATUS_UNAVAILABLE
    assert report.positional_reason
    assert all(score.positional_score is None for score in report.head_scores)


@pytest.mark.parametrize(
    ("embedding_shape", "unembedding_shape", "ov_shape"),
    [
        ((3, 4), (3, 3), (1, 3, 3)),  # embedding width differs from the OV matrices
        ((3, 3), (4, 3), (1, 3, 3)),  # unembedding has a different vocabulary size
        ((3, 3), (3, 3), (1, 3, 4)),  # OV matrix is not square at model width
        ((3, 3), (3, 3), (3, 3)),  # OV stack missing the head axis
    ],
)
def test_incompatible_dimensions_fail_with_an_explicit_error(embedding_shape, unembedding_shape, ov_shape) -> None:
    with pytest.raises(ValueError):
        score_copy_heads(
            embedding=np.zeros(embedding_shape),
            unembedding=np.zeros(unembedding_shape),
            ov_matrices=np.zeros(ov_shape),
        )
