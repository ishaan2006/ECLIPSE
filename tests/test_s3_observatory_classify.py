"""O2 / R02 auto failure classifier: acceptance test (written before the implementation).

Spec R02 gate: reviewed fixtures cover every class, overlapping cases, commutative expressions and unparsable outputs;
unknown cases are not forced into a convenient category. Primary order: syntax, operator/direction, copy plus
structure, copy only, then unknown. Labels are multi-label evidence plus one primary category.
Syntax validity is defined by reference/stage3_calc_evaluator.py; the classifier must agree with it.
"""

from __future__ import annotations

import random
import re

from reference.stage3_calc_evaluator import CalcRangeError, CalcSyntaxError
from tools.ffn_observatory.research.classify import (
    CLASSIFIER_VERSION,
    PRIMARY_COPY_ONLY,
    PRIMARY_COPY_PLUS_STRUCTURE,
    PRIMARY_NONE,
    PRIMARY_OPERATOR_DIRECTION,
    PRIMARY_SYNTAX,
    PRIMARY_UNKNOWN,
    PRIMARY_UNSCORED,
    classify_expression_pair,
    parse_expression_tree,
)


def test_syntax_failure_is_primary_even_when_structure_would_match() -> None:
    result = classify_expression_pair(gold="3 + 4", produced="3 + * 4")
    assert result.primary == PRIMARY_SYNTAX
    assert "syntax" in result.labels


def test_err_output_is_a_syntax_failure() -> None:
    result = classify_expression_pair(gold="12 / 4", produced="ERR")
    assert result.primary == PRIMARY_SYNTAX


def test_operator_substitution_is_operator_direction() -> None:
    result = classify_expression_pair(gold="12 / 4", produced="12 * 4")
    assert result.primary == PRIMARY_OPERATOR_DIRECTION
    assert "operator_substitution" in result.labels


def test_operand_reversal_of_non_commutative_operator_is_direction() -> None:
    result = classify_expression_pair(gold="12 - 4", produced="4 - 12")
    assert result.primary == PRIMARY_OPERATOR_DIRECTION
    assert "direction_reversal" in result.labels
    assert "operator_substitution" not in result.labels


def test_commutative_reordering_with_equal_value_is_not_a_failure() -> None:
    result = classify_expression_pair(gold="3 + 4", produced="4 + 3")
    assert result.primary == PRIMARY_NONE
    assert result.numerically_equal is True


def test_commutative_reordering_of_a_larger_expression_is_not_a_failure() -> None:
    result = classify_expression_pair(gold="3 + 4 * 2", produced="4 * 2 + 3")
    assert result.primary == PRIMARY_NONE


def test_grouping_change_without_operator_substitution_is_copy_plus_structure() -> None:
    # (3 + 4) * 2 = 14 versus 3 + (4 * 2) = 11: same operators, different grouping
    result = classify_expression_pair(gold="(3 + 4) * 2", produced="3 + (4 * 2)")
    assert result.primary == PRIMARY_COPY_PLUS_STRUCTURE
    assert "placement_change" in result.labels
    assert "operator_substitution" not in result.labels
    assert "direction_reversal" not in result.labels


def test_literal_only_difference_with_same_structure_is_copy_only() -> None:
    result = classify_expression_pair(gold="12 + 5", produced="12 + 7")
    assert result.primary == PRIMARY_COPY_ONLY
    assert "literal_change" in result.labels


def test_overlapping_direction_and_literal_change_takes_the_higher_priority_primary() -> None:
    result = classify_expression_pair(gold="12 - 4", produced="4 - 13")
    assert result.primary == PRIMARY_OPERATOR_DIRECTION
    assert {"direction_reversal", "literal_change"} <= set(result.labels)


def test_negative_literal_commutative_case_is_not_a_failure() -> None:
    # -3 * 4 = -12 and 3 * -4 = -12, with C-style division also checked below
    assert classify_expression_pair(gold="-3 * 4", produced="3 * -4").primary == PRIMARY_NONE


def test_c_style_division_is_compared_by_value() -> None:
    # -7 / 2 = -3 and 7 / -2 = -3 under truncation toward zero
    assert classify_expression_pair(gold="-7 / 2", produced="7 / -2").primary == PRIMARY_NONE


def test_unparsable_gold_is_unscored_and_never_a_category() -> None:
    result = classify_expression_pair(gold="12 + ", produced="12 + 3")
    assert result.primary == PRIMARY_UNSCORED
    assert result.gold_scored is False


def test_missing_gold_is_unscored() -> None:
    result = classify_expression_pair(gold=None, produced="12 + 3")
    assert result.primary == PRIMARY_UNSCORED


def test_range_error_output_is_flagged_but_not_called_syntax() -> None:
    result = classify_expression_pair(gold="12 + 3", produced="12345678 + 3")
    assert "range_error" in result.labels
    assert result.primary != PRIMARY_SYNTAX


def test_classifier_version_is_recorded() -> None:
    assert CLASSIFIER_VERSION == "failure-classes-v1"
    assert classify_expression_pair(gold="1 + 1", produced="1 + 1").classifier_version == CLASSIFIER_VERSION


def test_unknown_is_not_forced_into_a_convenient_category() -> None:
    # Only the classifier's explicit unknown path may return PRIMARY_UNKNOWN; equal-structure and equal-value rows
    # never reach it, and a differing value with no recognized relation must not be called copy-only.
    result = classify_expression_pair(gold="2 * (3 + 4)", produced="2 * 3 + 4")
    assert result.primary in (PRIMARY_COPY_PLUS_STRUCTURE, PRIMARY_UNKNOWN)
    assert result.primary != PRIMARY_COPY_ONLY


def test_parser_agrees_with_evaluator_on_random_valid_and_invalid_strings() -> None:
    """Fuzz: the parser's syntax verdict must equal the grammar verdict of the evaluator.

    The evaluator raises range errors (literal length, division by zero, overflow) during parsing, and those can
    come before a syntax error later in the same string. To read only the grammar, the oracle (a) shortens literals
    to seven digits, (b) replaces "/" and "%" with "*" (same token class, no division by zero), and (c) disables the
    value-range check while it runs. Only then can CalcSyntaxError mean a grammar failure.
    """
    from unittest import mock

    from reference import stage3_calc_evaluator as evaluator

    generator = random.Random(20261112)
    alphabet = list("0123456789+-*/%() ") + ["x", "=", "."]
    disagreements = []
    with mock.patch.object(evaluator._Parser, "_check_range", staticmethod(lambda value: value)):
        for _ in range(3000):
            length = generator.randint(1, 14)
            text = "".join(generator.choice(alphabet) for _ in range(length))
            grammar_only = re.sub(r"\d{8,}", "1234567", text).replace("/", "*").replace("%", "*")
            try:
                evaluator.evaluate_expression(grammar_only)
                grammar_ok = True
            except CalcSyntaxError:
                grammar_ok = False
            except CalcRangeError:
                grammar_ok = True
            if (parse_expression_tree(text) is not None) != grammar_ok:
                disagreements.append(text)
    assert disagreements == []
