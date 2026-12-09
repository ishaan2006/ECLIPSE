"""Independent hand cases for R29/R30 [host] behavior."""

import hashlib

import pytest
import torch

from tools.ffn_observatory.research.edit_sweep import (
    FinalEvalLedger,
    FinalEvalReuseError,
    candidate_state,
    run_edit_sweep,
    state_sha256,
)
from tools.ffn_observatory.research.weight_edit_preview import preview_weight_edits


def _sha(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def test_preview_matches_hand_computed_ties_clipping_norm_and_direction(tmp_path):
    checkpoint = tmp_path / "source.bin"
    checkpoint.write_bytes(b"frozen checkpoint fixture")
    original_hash = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    source = {"layer.weight": torch.tensor([1.0, -1.0, 0.0, 0.0, 0.0])}
    # At shift 1: 0.25 -> 0 (even tie), 0.75 -> 2, -0.75 -> -2,
    # and +/-64 -> clipped +/-127. These are exact hand-derived codes.
    delta = {"layer.weight": torch.tensor([0.25, 0.75, -0.75, 64.0, -64.0])}
    result = preview_weight_edits(source, delta, {"layer.weight": 1}, checkpoint_path=checkpoint)
    report = result.tensors["layer.weight"]
    assert report.codes.tolist() == [0, 2, -2, 127, -127]
    assert report.changed_code_count == 4
    assert report.parameter_code_count == 5
    assert report.changed_code_fraction == pytest.approx(4 / 5)
    assert report.clipping_count == 2
    assert report.decoded_delta_norm == pytest.approx((0.0 + 1.0 + 1.0 + 63.5**2 + 63.5**2) ** 0.5)
    expected_dot = 0.25 * 0 + 0.75 * 1.0 + (-0.75) * -1.0 + 64 * 63.5 + (-64) * -63.5
    requested_norm = (0.25**2 + 0.75**2 + 0.75**2 + 64**2 + 64**2) ** 0.5
    assert report.retained_projection == pytest.approx(expected_dot / requested_norm)
    assert report.cosine_alignment == pytest.approx(expected_dot / (requested_norm * report.decoded_delta_norm))
    assert result.source_checkpoint_sha256 == original_hash == result.source_checkpoint_sha256_after
    assert hashlib.sha256(checkpoint.read_bytes()).hexdigest() == original_hash
    assert source["layer.weight"].tolist() == [1.0, -1.0, 0.0, 0.0, 0.0]


def test_zero_delta_is_distinct_from_missing_shift_and_metrics_are_null():
    source = {"w": torch.tensor([0.0, 1.0])}
    preview = preview_weight_edits(source, {"w": torch.zeros(2)}, {"w": 0}).tensors["w"]
    assert preview.changed_code_count == 0
    assert preview.changed_code_fraction == 0.0
    assert preview.clipping_count == 0
    assert preview.decoded_delta_norm == 0.0
    assert preview.cosine_alignment is None
    assert preview.retained_projection is None
    with pytest.raises(ValueError, match="exactly one shift"):
        preview_weight_edits(source, {"w": torch.zeros(2)}, {})


def test_preview_refuses_nonfinite_values_and_shift_mutation_is_caller_owned():
    source = {"w": torch.tensor([0.0])}
    with pytest.raises(ValueError, match="finite"):
        preview_weight_edits(source, {"w": torch.tensor([float("nan")])}, {"w": 2})
    shifts = {"w": 3}
    preview_weight_edits(source, {"w": torch.tensor([0.1])}, shifts)
    assert shifts == {"w": 3}
    with pytest.raises(ValueError, match="shift"):
        preview_weight_edits(source, {"w": torch.tensor([0.1])}, {"w": True})


def test_identical_candidate_content_has_identical_hash_even_with_distinct_candidate_ids():
    incumbent = {"w": torch.tensor([0.0, 2.0])}
    deltas = {"w": torch.tensor([0.2, -0.2])}
    first, first_hash = candidate_state(incumbent, deltas, {"w": 2})
    second, second_hash = candidate_state(incumbent, {"w": deltas["w"].clone()}, {"w": 2})
    assert first_hash == second_hash == state_sha256(second)
    assert first is not incumbent and second is not incumbent
    assert torch.equal(first["w"], second["w"])


def test_sweep_never_accepts_pending_or_failed_and_preserves_incumbent():
    incumbent = {"w": torch.tensor([0.0, 0.0])}
    original = state_sha256(incumbent)
    rows = {f"row-{index}": False for index in range(5)}
    pending = {key: (True if index < 4 else None) for index, key in enumerate(rows)}
    failure = {key: index < 2 for index, key in enumerate(rows)}
    result = run_edit_sweep(
        incumbent,
        [
            {"candidate_id": "pending", "deltas": {"w": torch.tensor([0.2, 0.0])}, "outcomes": pending},
            {"candidate_id": "failed", "deltas": {"w": torch.tensor([0.3, 0.0])}, "outcomes": failure},
        ],
        {"w": 2}, rows, decode_mode="greedy", protocol_sha256=_sha("protocol"), suite_sha256=_sha("suite"),
    )
    assert [candidate["status"] for candidate in result["candidates"]] == ["pending", "fail"]
    assert result["accepted_candidate_sha256"] is None
    assert state_sha256(incumbent) == original


def test_evaluator_receives_isolated_candidate_states():
    incumbent = {"w": torch.tensor([0.0])}
    received = []

    def evaluate(state):
        received.append(state["w"].item())
        state["w"].fill_(999.0)  # A bad evaluator cannot mutate later candidates or the incumbent.
        return {f"row-{index}": index < 5 for index in range(8)}

    run_edit_sweep(
        incumbent,
        [
            {"candidate_id": "one", "deltas": {"w": torch.tensor([0.25])}},
            {"candidate_id": "two", "deltas": {"w": torch.tensor([0.5])}},
        ],
        {"w": 3}, {f"row-{index}": False for index in range(8)},
        decode_mode="greedy", protocol_sha256=_sha("protocol"), suite_sha256=_sha("suite"),
        selection_evaluator=evaluate,
    )
    assert received == [0.25, 0.5]
    assert incumbent["w"].item() == 0.0


def test_final_eval_reuse_refused_for_same_candidate_protocol_suite(tmp_path):
    incumbent = {"w": torch.tensor([0.0])}
    incumbent_rows = {f"row-{index}": False for index in range(8)}
    candidate_rows = {f"row-{index}": index < 5 for index in range(8)}
    delta = {"w": torch.tensor([0.2])}
    _candidate_state, candidate_hash = candidate_state(incumbent, delta, {"w": 3})
    ledger = FinalEvalLedger(tmp_path / "ledger.jsonl")
    args = {
        "incumbent": incumbent,
        "edit_grid": [{"candidate_id": "winner", "deltas": delta, "outcomes": candidate_rows}],
        "frozen_shifts": {"w": 3}, "incumbent_outcomes": incumbent_rows,
        "decode_mode": "greedy", "protocol_sha256": _sha("protocol"), "suite_sha256": _sha("suite"),
        "final_eval_ledger": ledger, "final_candidate_ids": ["winner"],
        "final_metrics_by_hash": {candidate_hash: {
            "45_token_loss": 3.0, "story_loss": 4.0, "syntax_rate": 0.99,
        }},
    }
    first = run_edit_sweep(**args)
    assert first["candidates"][0]["status"] == "pass"
    with pytest.raises(FinalEvalReuseError, match="already reserved"):
        run_edit_sweep(**args)


def test_final_eval_missing_metrics_are_pending_and_protected_search_is_refused(tmp_path):
    incumbent = {"w": torch.tensor([0.0])}
    row_map = {f"row-{index}": False for index in range(8)}
    candidate_rows = {f"row-{index}": index < 5 for index in range(8)}
    ledger = FinalEvalLedger(tmp_path / "ledger.jsonl")
    args = {
        "incumbent": incumbent,
        "edit_grid": [{"candidate_id": "winner", "deltas": {"w": torch.tensor([0.25])},
                       "outcomes": candidate_rows}],
        "frozen_shifts": {"w": 3}, "incumbent_outcomes": row_map, "decode_mode": "greedy",
        "protocol_sha256": _sha("protocol"), "suite_sha256": _sha("suite"),
        "final_eval_ledger": ledger, "final_candidate_ids": ["winner"],
    }
    pending = run_edit_sweep(**args)
    assert pending["candidates"][0]["status"] == "pending"
    with pytest.raises(FinalEvalReuseError):
        run_edit_sweep(**args)
    with pytest.raises(PermissionError, match="protected split"):
        run_edit_sweep(**{**args, "split": "final_eval", "final_candidate_ids": []})
