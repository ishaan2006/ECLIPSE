"""Acceptance tests for O41/O42 and the F52-guarded F53/F54 diagnostics."""
from __future__ import annotations

import json

import pytest

from tools.ffn_observatory.research.integer_parity import accuracy_gap, compare_outputs
from tools.ffn_observatory.research.monitor_probe import overfit_trip, read_frozen_probe_for_overfit_monitor
from tools.ffn_observatory.research.probe_audit import audit_candidate_against_reference, audit_frozen_probe
from tools.ffn_observatory.research.split_access import SplitAccessDenied, read_split_rows
from tools.ffn_observatory.research.split_registry import freeze_probe_split


def test_o41_exact_parity_and_row_alignment() -> None:
    qat = [{"row_id": "a", "output": [1, 2]}, {"row_id": "b", "output": "17"}]
    integer = [{"row_id": "a", "output": [1, 2]}, {"row_id": "b", "output": "18"}]
    result = compare_outputs(qat, integer)
    assert result["mismatch_row_ids"] == ["b"]
    assert result["measurement_labels"] == {"qat": "[host]", "integer": "[host-int]"}
    with pytest.raises(ValueError, match="row_id sets differ"):
        compare_outputs(qat, integer[:1])

def test_o42_e044_skips_under_three_and_runs_at_three() -> None:
    # Outcomes are paired by row. QAT is correct on rows i < 76 (76 correct). The E044 rule is the signed
    # QAT-minus-integer gap: 76 - 74 = 2 skips, 76 - 73 = 3 runs. Counts need end-to-end provenance (R42).
    qat = [{"record_type": "outcome", "row_id": str(i), "correct": i < 76} for i in range(133)]
    integer_two = [{"record_type": "outcome", "row_id": str(i), "correct": i < 74} for i in range(133)]
    integer_three = [{"record_type": "outcome", "row_id": str(i), "correct": i < 73} for i in range(133)]
    tokenizer = "a" * 64
    end_to_end = {"runner_name": "fixture", "runner_kind": "end_to_end_integer_runner",
                  "execution_path": "end_to_end_integer", "runner_git_commit": "abc1234",
                  "tokenizer_sha256": tokenizer, "grammar_sha256": "b" * 64,
                  "runtime_injection_sha256": "c" * 64, "evaluator_sha256": "d" * 64}
    qat_end_to_end = {**end_to_end, "runner_kind": "end_to_end_qat_runner", "execution_path": "end_to_end_qat"}
    assert accuracy_gap(qat, integer_two, qat_provenance=qat_end_to_end,
                        integer_provenance=end_to_end)["e044_gate"] == "skip"
    assert accuracy_gap(qat, integer_three, qat_provenance=qat_end_to_end,
                        integer_provenance=end_to_end)["e044_gate"] == "run"
    with pytest.raises(ValueError, match="expected 133"):
        accuracy_gap(qat[:132], integer_two[:132], qat_provenance=qat_end_to_end,
                     integer_provenance=end_to_end)
    assert accuracy_gap(qat, integer_three, qat_provenance=qat_end_to_end,
                        integer_provenance=None)["e044_gate"] == "blocked"

def test_f53_flags_exact_two_point_drop_and_unknown_empty_bucket() -> None:
    reference = [{"row_id": str(i), "class": "A", "digit_length": 1, "correct": True} for i in range(50)]
    candidate = [dict(row, correct=(i < 49)) for i, row in enumerate(reference)]
    report = audit_candidate_against_reference(candidate, reference)
    assert report["by_class"]["A"]["flagged"] is True
    assert report["by_class"]["A"]["difference_points"] == -2
    assert report["by_digit_length"][2]["status"] == "unknown"
    with pytest.raises(ValueError, match="identical probe rows"):
        audit_candidate_against_reference(candidate[:-1], reference)

def _frozen_probe(tmp_path):
    candidate_path = tmp_path / "candidate.jsonl"
    rows = [{"row_id": "r1", "class": "A", "digit_length": 1, "correct": True}]
    candidate_path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    frozen_dir = tmp_path / "frozen"
    freeze_probe_split(candidate_path=candidate_path, frozen_directory=frozen_dir, overlap_count=0,
                       overlap_report="zero overlaps")
    return rows, frozen_dir

def test_f53_and_f54_are_guarded_and_selection_is_refused(tmp_path) -> None:
    rows, frozen = _frozen_probe(tmp_path)
    log = tmp_path / "access.jsonl"
    assert audit_frozen_probe(rows, frozen_directory=frozen, log_path=log)["probe_access"]["principal"] == "e047_audit"
    assert read_frozen_probe_for_overfit_monitor(frozen, purpose="test", log_path=log) == rows
    registry = {"probe": {"path": frozen / "probes.jsonl", "status": "frozen"}}
    with pytest.raises(SplitAccessDenied):
        read_split_rows("probe", principal="selection_search", purpose="tune", registry=registry, log_path=log)
    events = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
    assert events[-1]["decision"] == "denied"
    assert events[-1]["principal"] == "selection_search"

def test_f54_boundary_missing_and_direction() -> None:
    assert overfit_trip(selection_delta_points=1, probe_delta_points=-2)["tripped"] is True
    assert overfit_trip(selection_delta_points=1, probe_delta_points=-1.99)["tripped"] is False
    assert overfit_trip(selection_delta_points=0, probe_delta_points=-5)["tripped"] is False
    assert overfit_trip(selection_delta_points=None, probe_delta_points=-5)["tripped"] is None
