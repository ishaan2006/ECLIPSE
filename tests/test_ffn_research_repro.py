import hashlib
import json

import pytest

from tools.ffn_observatory.research.config_diff import compare_resolved_runs
from tools.ffn_observatory.research.reproduce import create_recipe, reproduce_recipe


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def test_config_diff_empty_for_identical_reordered_config_and_path_aliases():
    shared = digest("same checkpoint bytes")
    left = {"config": {"seed": 4, "model": "tiny"}, "model_hash": shared,
            "checkpoint_path": "/runs/a/model.pt", "environment": {"python": "3.11"}}
    right = {"environment": {"python": "3.11"}, "checkpoint_path": "/archive/model.pt",
             "model_hash": shared, "config": {"model": "tiny", "seed": 4}}
    result = compare_resolved_runs(left, right)
    assert result["changes"] == []
    assert result["identical"] is True


def test_config_diff_keeps_unknown_and_distinguishes_absent_from_zero():
    result = compare_resolved_runs({"config": {"seed": 0}, "future_knob": None}, {"config": {}})
    assert "future_knob" in result["unknown_fields"]
    assert {row["field"] for row in result["semantic_changes"]} == {"config.seed", "future_knob"}
    absent = next(row for row in result["changes"] if row["field"] == "config.seed")
    assert absent["before"] == 0
    assert absent["after"] == {"$state": "missing"}


def test_config_diff_detects_changed_contents_even_when_paths_match():
    left = {"checkpoint_path": "model.pt", "model_hash": digest("old")}
    right = {"checkpoint_path": "model.pt", "model_hash": digest("new")}
    changes = compare_resolved_runs(left, right)["semantic_changes"]
    assert [change["field"] for change in changes] == ["model_hash"]


def test_recipe_reproduces_synthetic_csv_metric_end_to_end(tmp_path):
    artifact = tmp_path / "metrics.csv"
    artifact.write_text("score\n2\n4\n6\n", encoding="utf-8")
    recipe = create_recipe(
        run_hash=digest("run"), spec_hash=digest("spec"), artifact_path="metrics.csv",
        artifact_hash=hashlib.sha256(artifact.read_bytes()).hexdigest(),
        command=["python", "evaluate.py"], working_directory=".", environment={"PYTHONHASHSEED": "0"},
        query={"format": "csv", "operation": "mean", "column": "score"}, expected_result=4.0,
        access={"protected": False},
    )
    result = reproduce_recipe(recipe, artifact_root=tmp_path)
    assert result["result"] == 4.0
    assert result["matches"] is True
    assert result["status"] == "verified"


def test_protected_recipe_has_policy_only_and_needs_authorization(tmp_path):
    artifact = tmp_path / "protected.csv"
    artifact.write_text("score\n0\n", encoding="utf-8")
    recipe = create_recipe(
        run_hash=digest("run"), spec_hash=digest("spec"), artifact_path="protected.csv",
        artifact_hash=hashlib.sha256(artifact.read_bytes()).hexdigest(), command=["locked-evaluator"],
        working_directory=".", environment={}, query={"format": "csv", "operation": "count"},
        expected_result=1, access={"protected": True, "authorization_required": True},
    )
    encoded = json.dumps(recipe)
    assert "authorization_required" in encoded
    assert "score\\n0" not in encoded
    assert "row_data" not in recipe
    with pytest.raises(PermissionError, match="authorization"):
        reproduce_recipe(recipe, artifact_root=tmp_path)
    assert reproduce_recipe(recipe, artifact_root=tmp_path, authorized_protected_access=True)["matches"]


def test_recipe_rejects_tampered_artifact_and_path_escape(tmp_path):
    artifact = tmp_path / "rows.csv"
    artifact.write_text("score\n1\n", encoding="utf-8")
    recipe = create_recipe(
        run_hash=digest("run"), spec_hash=digest("spec"), artifact_path="rows.csv",
        artifact_hash=hashlib.sha256(artifact.read_bytes()).hexdigest(), command=["evaluate"],
        working_directory=".", environment={}, query={"format": "csv", "operation": "count"},
        expected_result=1, access={"protected": False},
    )
    artifact.write_text("score\n0\n", encoding="utf-8")
    with pytest.raises(ValueError, match="hash mismatch"):
        reproduce_recipe(recipe, artifact_root=tmp_path)
    recipe["artifacts"][0]["path"] = "../outside.csv"
    with pytest.raises(ValueError, match="escapes"):
        reproduce_recipe(recipe, artifact_root=tmp_path)
