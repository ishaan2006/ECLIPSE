"""Behavioral regression gates for R35/R70/R71/R78 diagnostics [host]."""
from __future__ import annotations

import pytest

from tools.ffn_observatory.research.piece_usage import piece_usage_stats, preview_piece_replacements
from tools.ffn_observatory.research.rollout_diversity import (
    measure_rollout_diversity,
    present_diversity_as_accuracy,
)
from tools.ffn_observatory.research.slot_tokens import preview_operand_slots, preview_slot_rewrite
from tools.ffn_observatory.research.token_curves import build_token_learning_curves


def test_r35_aligns_correctness_margin_and_loss_by_identity_and_separates_generation():
    report = build_token_learning_curves(
        ["a", "b"],
        {
            2: {"b": {"correct": True, "gold_margin": 0.0, "loss": 1.5}, "a": {"correct": False, "gold_margin": -2.0, "loss": 3.0}},
            3: {"a": {"correct": True, "gold_margin": 1.0, "loss": 0.0}},
        },
        free_generation_outcomes={2: {"a": "1+1", "b": "2+2"}},
    )
    assert report["rows"]["a"][0] == {"correct": False, "gold_margin": -2.0, "loss": 3.0}
    assert report["rows"]["a"][1] == {"correct": True, "gold_margin": 1.0, "loss": 0.0}
    assert report["rows"]["b"][1] is None
    assert report["free_generation"][2]["a"] == "1+1"
    assert report["checkpoints"][0]["mean_loss"] == 2.25


def test_r35_preserves_null_vs_zero_and_rejects_unknown_probe_rows():
    report = build_token_learning_curves(["r"], {0: {"r": {"correct": False, "gold_margin": 0.0, "loss": 0.0}}})
    assert report["rows"]["r"][0]["loss"] == 0.0
    with pytest.raises(ValueError, match="outside the frozen probe"):
        build_token_learning_curves(["r"], {0: {"other": True}})


def test_r70_detects_unsupported_literals_and_ambiguous_sources_and_uses_tokenizer_lengths():
    unsupported = preview_slot_rewrite("1+2+3", encode_length=len)
    assert unsupported["status"] == "unsupported"
    ambiguous = preview_operand_slots("8+8", {"left": "8", "right": "8"}, encode_length=len)
    assert ambiguous["status"] == "review"
    assert ambiguous["ambiguous"] is True
    negative = preview_slot_rewrite("-8+3", encode_length=len)
    assert negative["status"] == "resolvable"
    assert negative["original_value"] == negative["rewritten_value"] == -5
    malformed = preview_slot_rewrite("8/0", encode_length=len)
    assert malformed["status"] == "unsupported"
    actual_lengths = preview_slot_rewrite("8 + 8", encode_length=lambda s: len(s.split()))
    assert actual_lengths["original_token_length"] == 3


def test_r71_small_candidate_set_exclusions_and_replacement_preview_fingerprint():
    report = piece_usage_stats([[1, 2, 2]], {1: "a", 2: "b", 3: "<ctrl>", 4: "<reserved>"},
                               control_ids=[3], reserved_ids=[4])
    assert report["eligible_count"] == 2
    assert len(report["least_used_eligible"]) == 2
    assert 3 not in {row["id"] for row in report["least_used_eligible"]}
    assert 4 not in {row["id"] for row in report["least_used_eligible"]}
    preview = preview_piece_replacements("old-fingerprint", {2: "new-b"},
                                         encoding_check=lambda proposed: proposed[2] == "new-b",
                                         weight_compatibility="reinitialize changed embedding row")
    assert preview["encoding_checks_passed"] is True
    assert preview["proposed_tokenizer_fingerprint"] != "old-fingerprint"
    assert preview["mutated_current_tokenizer"] is False


def test_r78_invalid_samples_stay_in_coverage_and_accuracy_claim_is_refused():
    rows = measure_rollout_diversity([
        {"prompt_id": "p", "rollout_index": 0, "student_expression": "1 + 1", "gold_expression": "2", "validity": "valid", "decoding_mode": "greedy"},
        {"prompt_id": "p", "rollout_index": 1, "student_expression": "??", "gold_expression": "2", "validity": "invalid", "decoding_mode": "sampled"},
    ])
    assert rows[0]["rollouts"] == 2
    assert rows[0]["validity_counts"] == {"invalid": 1, "valid": 1}
    assert rows[0]["metadata"]["decoding_modes"] == ["greedy", "sampled"]
    with pytest.raises(ValueError, match="diversity is not accuracy"):
        present_diversity_as_accuracy(rows)
