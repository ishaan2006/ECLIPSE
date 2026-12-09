"""R122 bookmark lineage and protected split refusal using synthetic rows only."""
from __future__ import annotations

import json

import pytest

from tools.ffn_observatory.research.bookmarks import (
    BookmarkRefused,
    bookmark_row,
    build_exploratory_pool,
    write_exploratory_pool,
)
from tools.ffn_observatory.research.minimal_pairs import TRAILING_ZERO, SourceRow


def row(row_id="dev-1", role="development", expression="5+2", text="I have 5 plus 2"):
    return SourceRow(row_id, text, expression, role)


def test_bookmark_pair_pool_has_complete_lineage_and_is_exploratory_only():
    source = row()
    mark = bookmark_row(source, dataset_version="synthetic-v1", reason="synthetic failure")
    pool = build_exploratory_pool([source], bookmarks=[mark], dataset_version="synthetic-v1", seed=7,
                                  transformation_ids=[TRAILING_ZERO])
    entry, = pool["entries"]
    assert pool["pool_role"] == "exploratory_probe"
    assert pool["evidence_class"] == "exploratory_only_not_held_out"
    assert (entry["parent_row_id"], entry["source_split_role"], entry["split_role"]) == (
        "dev-1", "development", "exploratory_probe")
    assert entry["dataset_version"] == "synthetic-v1"
    assert entry["transformation_id"] == "trailing_zero"
    assert entry["answer_text"] == "52"
    assert entry["changed_span"] is not None


@pytest.mark.parametrize("role", ["probe", "final_eval", "protected", "training"])
def test_protected_or_non_development_source_rows_are_refused(role):
    with pytest.raises(BookmarkRefused):
        bookmark_row(row(role=role), dataset_version="synthetic-v1", reason="should refuse")


def test_pool_refuses_bookmark_content_changed_after_creation():
    original = row()
    mark = bookmark_row(original, dataset_version="synthetic-v1", reason="synthetic failure")
    altered = row(text="different question")
    with pytest.raises(ValueError, match="content changed"):
        build_exploratory_pool([altered], bookmarks=[mark], dataset_version="synthetic-v1", seed=7,
                               transformation_ids=[TRAILING_ZERO])


def test_protected_duplicate_match_is_refused_and_zero_is_a_valid_answer():
    source = row(expression="5*0", text="I have 5 times 0")
    mark = bookmark_row(source, dataset_version="synthetic-v1", reason="zero boundary")
    # Trailing-zero transform produces 50*0 = 0; this is a real zero answer, not missing data.
    protected_duplicate = row("probe-1", "probe", expression="50*0", text="I have 50 times 0")
    pool = build_exploratory_pool([source], bookmarks=[mark], dataset_version="synthetic-v1", seed=3,
                                  protected_rows=[protected_duplicate], transformation_ids=[TRAILING_ZERO])
    assert pool["entries"] == []
    assert pool["refusals"][0]["kind"] == "protected_match"
    assert pool["refusals"][0]["parent_row_id"] == "dev-1"


def test_zero_answer_is_present_and_artifact_cannot_overwrite(tmp_path):
    source = row(expression="5*1", text="I have 5 times 1")
    mark = bookmark_row(source, dataset_version="synthetic-v1", reason="zero boundary")
    # A distinct source with a valid zero result proves numeric zero is retained as a value.
    source = row(expression="5*0", text="I have 5 times 0")
    mark = bookmark_row(source, dataset_version="synthetic-v1", reason="zero boundary")
    pool = build_exploratory_pool([source], bookmarks=[mark], dataset_version="synthetic-v1", seed=0,
                                  transformation_ids=[TRAILING_ZERO])
    assert pool["entries"][0]["answer_text"] == "0"
    destination = tmp_path / "pool.json"
    write_exploratory_pool(pool, destination)
    assert json.loads(destination.read_text())["evidence_class"] == "exploratory_only_not_held_out"
    with pytest.raises(FileExistsError):
        write_exploratory_pool(pool, destination)

