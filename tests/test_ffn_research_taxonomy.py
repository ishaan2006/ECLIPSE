import json

import pytest

from tools.ffn_observatory.research.split_access import SplitAccessDenied
from tools.ffn_observatory.research.taxonomy import (
    Taxonomy,
    freeze_and_save,
    freeze_taxonomy,
    preview_taxonomy,
    protected_aggregate_counts,
)


def draft():
    return Taxonomy.draft("bucket-v1", {
        "category": ["arithmetic", "syntax"],
        "operator": ["+", "-"],
        "digit_length": ["1", "2"],
        "phrasing_arm": ["plain", "story"],
    })


def test_preview_hand_counts_and_separates_ambiguous_unassigned_and_zero():
    rows = [
        {"row_id": "a", "category": "arithmetic", "operator": "+", "digit_length": "1", "phrasing_arm": "plain"},
        {"row_id": "b", "category": "arithmetic", "operator": "+", "digit_length": "1", "phrasing_arm": "plain"},
        {"row_id": "amb", "category": "arithmetic", "operator": ["+", "-"], "digit_length": "1", "phrasing_arm": "plain"},
        {"row_id": "missing", "category": "syntax", "operator": "-", "digit_length": "2"},
        {"row_id": "bad", "category": "arithmetic", "operator": "*", "digit_length": "1", "phrasing_arm": "plain"},
    ]
    result = preview_taxonomy(rows, draft())
    assert result["assigned_count"] == 2
    assert result["ambiguous_row_ids"] == ["amb"]
    assert result["unassigned_row_ids"] == ["missing", "bad"]
    assert result["bucket_counts"] == [{
        "category": "arithmetic", "operator": "+", "digit_length": "1", "phrasing_arm": "plain", "count": 2,
    }]
    assert len(result["bucket_counts"]) == 1  # all other declared buckets have count zero


def test_frozen_taxonomy_is_immutable_and_create_only(tmp_path):
    frozen = freeze_taxonomy(draft())
    assert frozen.sha256 and len(frozen.sha256) == 64
    with pytest.raises(ValueError, match="immutable"):
        frozen.revise({axis: values for axis, values in frozen.domains})
    with pytest.raises(ValueError, match="only a draft"):
        freeze_taxonomy(frozen)
    target = tmp_path / "frozen.json"
    freeze_and_save(draft(), target)
    with pytest.raises(FileExistsError):
        freeze_and_save(draft(), target)


def test_protected_split_requires_frozen_taxonomy_and_returns_aggregate_only(tmp_path):
    data = tmp_path / "probe.jsonl"
    rows = [
        {"row_id": "secret-row", "prompt": "private prompt", "category": "arithmetic", "operator": "+",
         "digit_length": "1", "phrasing_arm": "plain"},
        {"row_id": "also-secret", "category": "syntax", "operator": "-", "digit_length": "2",
         "phrasing_arm": "story"},
    ]
    data.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    import hashlib
    digest = hashlib.sha256(data.read_bytes()).hexdigest()
    registry = {"probe": {"status": "frozen", "path": str(data), "sha256": digest}}
    kwargs = {"split": "probe", "principal": "monitor", "purpose": "taxonomy-aggregate", "registry": registry,
              "log_path": tmp_path / "access.jsonl", "candidate_id": "candidate-1", "split_hash": digest}
    with pytest.raises(ValueError, match="frozen taxonomy"):
        protected_aggregate_counts(taxonomy=draft(), **kwargs)
    with pytest.raises(SplitAccessDenied):
        protected_aggregate_counts(taxonomy=freeze_taxonomy(draft()), **{**kwargs, "principal": "selection_search"})
    summary = protected_aggregate_counts(taxonomy=freeze_taxonomy(draft()), **kwargs)
    assert summary["row_count"] == summary["assigned_count"] == 2
    assert "row_id" not in str(summary) and "prompt" not in str(summary)
    assert len(summary["bucket_counts"]) == 2
    events = [json.loads(line) for line in (tmp_path / "access.jsonl").read_text().splitlines()]
    assert [event["decision"] for event in events] == ["denied", "allowed"]
    assert events[-1]["output_scope"] == "protected_aggregate"


def test_final_eval_and_unknown_splits_are_not_reachable_via_protected_aggregate(tmp_path):
    tax = freeze_taxonomy(draft())
    registry = {"final_eval": {"status": "frozen", "path": str(tmp_path / "never-open"), "sha256": "x"}}
    with pytest.raises(SplitAccessDenied, match="O47 broker"):
        protected_aggregate_counts(taxonomy=tax, split="final_eval", principal="monitor", purpose="test",
                                   registry=registry, log_path=tmp_path / "events.jsonl")
