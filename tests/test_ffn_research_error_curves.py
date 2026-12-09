from __future__ import annotations

import pytest

from tools.ffn_observatory.research.error_curves import aggregate_error_curves
from tools.ffn_observatory.research.operator_confusion import operator_confusion


def _bucket(report, dimension, bucket):
    return next(item for item in report["buckets"]
                if item["dimension"] == dimension and item["bucket"] == bucket)


def test_error_curves_hand_counts_uneven_lengths_and_deduplicates_repeated_digits():
    rows = [
        {"row_id": "a", "operands": ["121"], "source_digits": "121", "output_digits": "12",
         "category": "sub", "decode_mode": "greedy", "correct": False},
        {"row_id": "b", "operands": ["34"], "source_digits": "34", "output_digits": "34",
         "category": "add", "decode_mode": "greedy", "correct": True},
    ]
    result = aggregate_error_curves(rows, seed=17, bootstrap_samples=100)
    assert _bucket(result, "operand_length", "operand_0:3")["errors"] == 1
    assert _bucket(result, "operand_length", "operand_0:3")["denominator"] == 1
    assert _bucket(result, "source_digit_index", "operand_0:from_right_0")["denominator"] == 2
    assert _bucket(result, "repeated_digit_pattern", "repeated")["denominator"] == 1
    assert _bucket(result, "output_digit_index", "from_right_2")["denominator"] == 0
    assert _bucket(result, "output_digit_index", "from_right_2")["rate"] is None
    assert _bucket(result, "output_digit_index", "from_right_2")["confidence_interval"] is None


def test_error_curve_unknown_verdict_has_null_rate_and_modes_cannot_pool_implicitly():
    rows = [{"row_id": "a", "operand": "0", "decode_mode": "x", "correct": None}]
    report = aggregate_error_curves(rows, seed=3, bootstrap_samples=3)
    item = _bucket(report, "operand_length", "operand_0:1")
    assert item["denominator"] == 1 and item["errors"] == 0 and item["rate"] is None
    with pytest.raises(ValueError, match="cannot be pooled"):
        aggregate_error_curves(rows + [{**rows[0], "row_id": "b", "decode_mode": "y"}], seed=1)


def test_error_curves_reject_protected_split_and_invalid_digit_inputs():
    with pytest.raises(ValueError, match="protected split"):
        aggregate_error_curves([{"split": "final_eval", "operand": "1", "decode_mode": "x"}], seed=0)
    with pytest.raises(ValueError, match="decimal digits"):
        aggregate_error_curves([{"operand": "1+2", "decode_mode": "x", "correct": True}], seed=0)


def test_operator_confusion_counts_substitution_reversal_extra_and_syntax_failure():
    rows = [
        {"row_id": "sub", "gold_expression": "8/2", "predicted_expression": "8*2"},
        {"row_id": "rev", "gold_expression": "8-2", "predicted_expression": "2-8"},
        {"row_id": "multi", "gold_expression": "8-2+1", "predicted_expression": "8-2"},
        {"row_id": "bad", "gold_expression": "8/2", "predicted_expression": "8/"},
    ]
    report = operator_confusion(rows, task_direction="preserve_operand_order")
    expression = report["expression_level"]
    divide_to_multiply = next(row for row in expression["cells"] if row["gold"] == "operators=/;operands=8,2")
    assert divide_to_multiply["predicted"]["operators=*;operands=8,2"] == 1
    reverse_direction = next(row for row in expression["cells"] if row["gold"] == "operators=-;operands=8,2")
    assert reverse_direction["predicted"]["operators=-;operands=2,8"] == 1
    occurrence = {row["gold"]: row for row in report["occurrence_level"]["cells"]}
    assert occurrence["/"]["predicted"]["*"] == 1
    assert occurrence["-"]["predicted"]["-"] == 2
    assert occurrence["+"]["predicted"]["<missing>"] == 1
    assert occurrence["/"]["predicted"]["<unparseable>"] == 1
    assert report["expression_level"]["total_denominator"] == 4


def test_operator_confusion_keeps_no_operator_missing_extra_and_protected_rejection():
    rows = [
        {"gold_expression": "2", "predicted_expression": "2+3"},
        {"gold_expression": "2+3", "predicted_expression": "2"},
    ]
    report = operator_confusion(rows)
    rows_by_source = {row["gold"]: row for row in report["occurrence_level"]["cells"]}
    assert rows_by_source["<no_operator>"]["predicted"]["+"] == 1
    assert rows_by_source["+"]["predicted"]["<missing>"] == 1
    with pytest.raises(ValueError, match="protected split"):
        operator_confusion([{"split": "probe", "gold_expression": "1", "predicted_expression": "1"}])
