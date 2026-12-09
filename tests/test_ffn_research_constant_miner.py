"""Acceptance tests for the R59 constant-set miner using synthetic rows."""

import pytest

from tools.ffn_observatory.research.constant_miner import (
    ConstantCount,
    c_table_sha256,
    diff_constant_sets,
    emit_c_constant_table,
    mine_constant_counts,
)


def test_support_is_row_count_and_occurrences_are_counted_separately() -> None:
    rows = [
        {"text": "calc <calc>10 + 10</calc> and <calc>2</calc>"},
        {"text": "<calc>10*3</calc>"},
        {"text": "<calc>4</calc> outside 777"},
    ]
    assert mine_constant_counts(rows, minimum_support=2) == (
        # Hand-counted: 10 is in two rows and occurs three times.
        ConstantCount("10", row_support=2, occurrence_count=3),
    )


def test_threshold_boundary_and_extractor_scope_are_explicit() -> None:
    rows = [{"text": "<calc>007 + 7 + -3</calc>"}, {"text": "<calc>7</calc>"}]
    counts = mine_constant_counts(rows, minimum_support=2)
    assert [(item.literal, item.row_support, item.occurrence_count) for item in counts] == [("7", 2, 2)]
    assert mine_constant_counts(rows, minimum_support=3) == ()


def test_diff_does_not_mutate_sets_and_table_hash_is_stable_and_content_sensitive() -> None:
    baseline = {"2", "10"}
    mined = {"2", "3"}
    assert diff_constant_sets(mined, baseline) == {"added": ["3"], "removed": ["10"], "unchanged": ["2"]}
    assert baseline == {"2", "10"}
    table = emit_c_constant_table(("3", "2"))
    assert table == emit_c_constant_table(("2", "3"))
    assert c_table_sha256(("3", "2")) == c_table_sha256(("2", "3"))
    assert c_table_sha256(("2", "3")) != c_table_sha256(("2", "4"))


@pytest.mark.parametrize("support", [0, -1, True, 1.5])
def test_invalid_support_is_rejected(support: object) -> None:
    with pytest.raises(ValueError, match="positive integer"):
        mine_constant_counts([{"text": "<calc>1</calc>"}], minimum_support=support)  # type: ignore[arg-type]


def test_malformed_rows_and_empty_snapshot_fail_closed() -> None:
    with pytest.raises(TypeError, match="string 'text'"):
        mine_constant_counts([{"utterance": "<calc>1</calc>"}], minimum_support=1)
    with pytest.raises(ValueError, match="at least one row"):
        mine_constant_counts([], minimum_support=1)
