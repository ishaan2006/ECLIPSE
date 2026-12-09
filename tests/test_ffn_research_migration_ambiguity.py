from __future__ import annotations

import pytest

from tools.ffn_observatory.research.ambiguity_flagger import flag_row_ambiguity, flag_rows_ambiguity
from tools.ffn_observatory.research.class_migration import class_migration_table


def test_migration_conserves_hand_counted_union_with_missing_unknown_and_correct():
    baseline = [
        {"row_id": "fixed", "primary_class": "syntax"},
        {"row_id": "recovered", "correct": False, "primary_class": "unknown"},
        {"row_id": "lost", "correct": True},
        {"row_id": "unscored", "correct": None, "primary_class": None},
    ]
    candidate = [
        {"row_id": "fixed", "primary_class": "syntax"},
        {"row_id": "recovered", "correct": True},
        {"row_id": "new", "primary_class": "arithmetic"},
        {"row_id": "unscored", "correct": False, "primary_class": "unknown"},
    ]
    report = class_migration_table(
        baseline, candidate, taxonomy_version="failure-classes-v1",
        baseline_taxonomy_version="failure-classes-v1", candidate_taxonomy_version="failure-classes-v1",
        taxonomy=("syntax", "arithmetic"),
    )
    # Four baseline IDs plus one candidate-only ID. The lost correct row moves to explicit missing.
    assert report["row_count"] == 5
    assert report["matrix"]["syntax"]["syntax"] == 1
    assert report["matrix"]["unknown"]["correct"] == 1
    assert report["matrix"]["correct"]["missing"] == 1
    assert report["matrix"]["unknown"]["unknown"] == 1
    assert report["matrix"]["missing"]["arithmetic"] == 1
    assert sum(report["outgoing_totals"].values()) == sum(report["incoming_totals"].values()) == 5
    assert report["baseline_only_row_count"] == report["candidate_only_row_count"] == 1


def test_migration_rejects_version_drift_and_duplicate_ids_and_preserves_zero_rows():
    args = {
        "taxonomy_version": "v1", "baseline_taxonomy_version": "v1", "candidate_taxonomy_version": "v1",
        "taxonomy": ("syntax",),
    }
    empty = class_migration_table([], [], **args)
    assert empty["row_count"] == 0
    assert all(value == 0 for value in empty["outgoing_totals"].values())
    with pytest.raises(ValueError, match="version mismatch"):
        class_migration_table([], [], **{**args, "candidate_taxonomy_version": "v2"})
    with pytest.raises(ValueError, match="duplicate baseline row_id"):
        class_migration_table([{"row_id": "x"}, {"row_id": "x"}], [], **args)
    with pytest.raises(ValueError, match="not in the fixed taxonomy"):
        class_migration_table([{"row_id": "x", "primary_class": "invented"}], [], **args)


def test_ambiguity_flags_repeated_digits_values_prefixes_mentions_and_constants():
    report = flag_row_ambiguity(
        {
            "row_id": "ambiguous",
            "prompt": "compute 3 + 351 + 3 + 7",
            "expression": "3+3+7",
            "operand_mentions": ["first 3", "second 3", "the 7"],
        },
        declared_constants=("7", "11"),
    )
    assert report["lexical"]["repeated_digits"] == ["3"]
    assert report["lexical"]["repeated_numeric_values"] == {"3": 2}
    assert report["lexical"]["multiple_plausible_operand_mentions"] == ["3"]
    assert report["lexical"]["shared_prefix_values"] == ["3"]
    assert report["lexical"]["source_less_declared_constants"] == []
    assert report["semantic"]["multiple_operand_references"] is True
    assert report["semantic"]["copy_alignment"]["ambiguous_digit_indices"] == [0, 1, 2]


def test_ambiguity_declared_source_less_constant_and_non_ambiguous_control():
    constant = flag_row_ambiguity(
        {"row_id": "constant", "prompt": "compute 4 + 5", "expression": "4+11"},
        declared_constants=("11",),
    )
    assert constant["lexical"]["source_less_declared_constants"] == ["11"]
    assert constant["semantic"]["multiple_operand_references"] is None

    control = flag_row_ambiguity({"row_id": "clear", "prompt": "compute 4 + 5", "expression": "4+5"})
    assert control["lexical"]["repeated_digits"] == []
    assert control["lexical"]["repeated_numeric_values"] == {}
    assert control["lexical"]["multiple_plausible_operand_mentions"] == []
    assert control["lexical"]["shared_prefix_values"] == []
    assert control["lexical"]["source_less_declared_constants"] == []
    assert control["semantic"]["multiple_operand_references"] is None


def test_ambiguity_reports_unsupported_template_as_unavailable_and_rejects_duplicate_rows():
    unsupported = flag_row_ambiguity(
        {"row_id": "outside", "prompt": "please add 4 and 5", "expression": "4+5"}
    )
    assert unsupported["semantic"]["copy_alignment"]["status"] == "unavailable"
    with pytest.raises(ValueError, match="duplicate row_id"):
        flag_rows_ambiguity([
            {"row_id": "same", "prompt": "what is 1", "expression": "1"},
            {"row_id": "same", "prompt": "what is 2", "expression": "2"},
        ])
