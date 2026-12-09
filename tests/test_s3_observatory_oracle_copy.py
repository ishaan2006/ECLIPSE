"""O26 / R26 oracle-copy ceiling: acceptance test (written before the implementation).

Gate (R26): the identity oracle leaves already-correct literals intact; operator errors remain possible; the oracle
never changes operators or grouping; unaligned literal counts are reported, not guessed. Gold is used because this is an
explicit oracle, not deployable inference. The historical 130/150 figure is not used anywhere.
"""

from __future__ import annotations

from tools.ffn_observatory.research.oracle_copy import (
    ORACLE_VERSION,
    extract_calc_expression,
    numeric_literal_spans,
    oracle_expression,
    oracle_verdict,
)


def test_identity_oracle_leaves_correct_literals_and_output_intact() -> None:
    result = oracle_expression(gold="12 + 5", produced="12 + 5")
    assert result.status == "no_change"
    assert result.expression == "12 + 5"


def test_wrong_literal_is_replaced_by_the_aligned_gold_literal_and_spacing_is_kept() -> None:
    result = oracle_expression(gold="351 + 7", produced="35 + 7")
    assert result.status == "substituted"
    assert result.expression == "351 + 7"
    assert oracle_verdict(gold="351 + 7", produced="35 + 7", gold_result="358")["oracle_numerically_correct"] is True


def test_operator_error_remains_after_the_oracle() -> None:
    verdict = oracle_verdict(gold="12 / 4", produced="12 * 4", gold_result="3")
    assert verdict["oracle_expression"] == "12 * 4"
    assert verdict["oracle_numerically_correct"] is False
    assert verdict["remaining_failure_class"] == "operator_direction"


def test_grouping_error_is_not_repaired_by_the_oracle() -> None:
    # (3 + 4) * 2 = 14 versus 3 + (4 * 2) = 11: literals already match, so the oracle must not touch the grouping
    verdict = oracle_verdict(gold="(3 + 4) * 2", produced="3 + (4 * 2)", gold_result="14")
    assert verdict["oracle_expression"] == "3 + (4 * 2)"
    assert verdict["oracle_numerically_correct"] is False
    assert verdict["remaining_failure_class"] == "copy_plus_structure"


def test_unaligned_literal_counts_are_reported_and_not_substituted() -> None:
    result = oracle_expression(gold="12 + 3", produced="12 + 3 + 4")
    assert result.status == "unaligned_literal_count"
    assert result.expression == "12 + 3 + 4"


def test_syntax_invalid_model_output_has_no_oracle_result() -> None:
    result = oracle_expression(gold="12 + 3", produced="12 + * 3")
    assert result.status == "produced_syntax_invalid"


def test_missing_or_unparsable_gold_is_unscored() -> None:
    assert oracle_expression(gold=None, produced="1 + 1").status == "gold_missing"
    assert oracle_expression(gold="1 + ", produced="1 + 1").status == "gold_unparsable"


def test_negative_literal_is_aligned_by_its_digits_and_the_sign_is_kept() -> None:
    result = oracle_expression(gold="-3 * 4", produced="-7 * 4")
    assert result.expression == "-3 * 4"
    assert result.status == "substituted"


def test_calc_span_extraction_and_literal_spans() -> None:
    assert extract_calc_expression("<calc>48+78</calc>126 apples.") == "48+78"
    assert extract_calc_expression("no span here") is None
    assert [s for s, _, _ in numeric_literal_spans("12 + 345")] == ["12", "345"]


def test_oracle_version_is_recorded() -> None:
    assert ORACLE_VERSION == "oracle-copy-positional-v1"


def test_syntax_invalid_output_is_labelled_syntax_not_unscored() -> None:
    verdict = oracle_verdict(gold="12 + 3", produced="12 + * 3", gold_result="15")
    assert verdict["oracle_status"] == "produced_syntax_invalid"
    assert verdict["remaining_failure_class"] == "syntax"
    missing = oracle_verdict(gold=None, produced="1 + 1", gold_result="2")
    assert missing["remaining_failure_class"] is None
