"""Tests for R56 selection reuse counter [host].

Verifies:
- Redisplay does not increment counter; new decisions do.
- Persistence across restart in tamper-evident ledger.
- Independent hand-computed FWER and Bonferroni union bounds.
- Null-versus-zero cases (m=0 vs score=0 vs NaN/None).
- Adversarial tamper-detection and integrity verification.
- Protected split and path refusal.
- Integration with R28 (knob sweep), R30 (edit sweep), R46 (paired gate), R47 (eval ledger), R87 (dream trials).
- CLI invocation.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from tools.ffn_observatory.research.gates import PairedSelectionResult
from tools.ffn_observatory.research.selection_reuse import (
    EVENT_CANDIDATE_SCORE,
    RESULT_LABEL,
    LedgerIntegrityError,
    ProtectedAccessError,
    SelectionReuseCounter,
    SelectionReuseLedger,
    assess_selection_risk,
    bonferroni_union_bound,
    family_wise_error_rate_independent,
    main,
)


def test_redisplay_does_not_increment_counter(tmp_path: Path):
    ledger_file = tmp_path / "selection_reuse.jsonl"
    counter = SelectionReuseCounter(ledger_file)

    assert counter.distinct_decisions_count == 0
    assert counter.redisplay_count == 0
    assert counter.total_events == 0

    # 1. New candidate score
    res1 = counter.record_candidate_score("cand-1", 0.85, config={"top_k": 5})
    assert res1.is_new_decision is True
    assert res1.distinct_decisions_count == 1
    assert res1.redisplay_count == 0
    assert res1.total_events == 1
    assert counter.distinct_decisions_count == 1
    assert counter.redisplay_count == 0

    # 2. Redisplay exact same decision
    res2 = counter.record_candidate_score("cand-1", 0.85, config={"top_k": 5})
    assert res2.is_new_decision is False
    assert res2.distinct_decisions_count == 1  # DOES NOT INCREMENT!
    assert res2.redisplay_count == 1
    assert res2.total_events == 2
    assert counter.distinct_decisions_count == 1
    assert counter.redisplay_count == 1

    # 3. Another redisplay
    res3 = counter.record_candidate_score("cand-1", 0.85, config={"top_k": 5})
    assert res3.is_new_decision is False
    assert res3.distinct_decisions_count == 1
    assert res3.redisplay_count == 2
    assert counter.distinct_decisions_count == 1

    # 4. A distinct decision (different score / config)
    res4 = counter.record_candidate_score("cand-1", 0.90, config={"top_k": 10})
    assert res4.is_new_decision is True
    assert res4.distinct_decisions_count == 2
    assert res4.redisplay_count == 2
    assert counter.distinct_decisions_count == 2

    # 5. Ranking decision
    res5 = counter.record_ranking_decision("cand-1", ["cand-1", "cand-2"])
    assert res5.is_new_decision is True
    assert res5.distinct_decisions_count == 3

    # Redisplay ranking decision
    res6 = counter.record_ranking_decision("cand-1", ["cand-1", "cand-2"])
    assert res6.is_new_decision is False
    assert res6.distinct_decisions_count == 3
    assert res6.redisplay_count == 3


def test_persisted_across_restart(tmp_path: Path):
    ledger_file = tmp_path / "ledger_restart.jsonl"

    counter1 = SelectionReuseCounter(ledger_file)
    counter1.record_candidate_score("cand-a", 0.75)
    counter1.record_candidate_score("cand-b", 0.80)
    counter1.record_ranking_decision("cand-b", ["cand-b", "cand-a"])
    # Redisplay cand-a
    counter1.record_candidate_score("cand-a", 0.75)

    assert counter1.distinct_decisions_count == 3
    assert counter1.redisplay_count == 1
    assert counter1.total_events == 4

    # Close and restart fresh instance from the same ledger path
    counter2 = SelectionReuseCounter(ledger_file)
    assert counter2.distinct_decisions_count == 3
    assert counter2.redisplay_count == 1
    assert counter2.total_events == 4

    # Redisplaying an event that was created in session 1 still does not increment in session 2!
    res = counter2.record_candidate_score("cand-b", 0.80)
    assert res.is_new_decision is False
    assert res.distinct_decisions_count == 3
    assert res.redisplay_count == 2
    assert counter2.distinct_decisions_count == 3


def test_hand_computed_analytic_fwer_and_union_bounds():
    # 1. m = 0: exactly 0.0
    assert family_wise_error_rate_independent(0, alpha=0.05) == 0.0
    assert bonferroni_union_bound(0, alpha=0.05) == 0.0

    # 2. m = 1, alpha = 0.05: exactly 0.05
    assert family_wise_error_rate_independent(1, alpha=0.05) == pytest.approx(0.05)
    assert bonferroni_union_bound(1, alpha=0.05) == pytest.approx(0.05)

    # 3. m = 2, alpha = 0.05:
    # FWER = 1 - (1 - 0.05)^2 = 1 - 0.95^2 = 1 - 0.9025 = 0.0975 (exact analytic value)
    # Union bound = 2 * 0.05 = 0.10
    assert family_wise_error_rate_independent(2, alpha=0.05) == pytest.approx(0.0975)
    assert bonferroni_union_bound(2, alpha=0.05) == pytest.approx(0.10)

    # 4. m = 3, alpha = 0.10:
    # FWER = 1 - (1 - 0.1)^3 = 1 - 0.9^3 = 1 - 0.729 = 0.271 (exact analytic value)
    # Union bound = 3 * 0.1 = 0.30
    assert family_wise_error_rate_independent(3, alpha=0.10) == pytest.approx(0.271)
    assert bonferroni_union_bound(3, alpha=0.10) == pytest.approx(0.30)

    # 5. Large m cap on union bound: m = 25, alpha = 0.05:
    # FWER = 1 - (0.95)^25 = 1 - 0.277389573... = 0.7226104268...
    # Union bound = min(1.0, 25 * 0.05) = min(1.0, 1.25) = 1.0 (capped)
    expected_fwer_25 = 1.0 - (0.95**25)
    assert family_wise_error_rate_independent(25, alpha=0.05) == pytest.approx(expected_fwer_25)
    assert bonferroni_union_bound(25, alpha=0.05) == 1.0

    # 6. Check report disclosures
    report = assess_selection_risk(distinct_decisions_count=2, alpha=0.05)
    assert report.measurement_label == RESULT_LABEL
    assert report.split == "selection"
    assert report.selection_row_count == 133
    assert report.distinct_decisions_count == 2
    assert report.illustrative_fwer_independent == pytest.approx(0.0975)
    assert report.bonferroni_union_bound == pytest.approx(0.10)
    assert "statistically independent" in report.assumptions["fwer_independent"]
    assert "Bonferroni" in report.assumptions["bonferroni_union_bound"]
    assert "Adaptive correlated searches do not have a reliable universal corrected p-value" in report.adaptive_warning


def test_null_versus_zero_distinctions(tmp_path: Path):
    ledger_file = tmp_path / "null_vs_zero.jsonl"
    counter = SelectionReuseCounter(ledger_file)

    # Score of real 0.0 is a legitimate score and MUST increment distinct decision count
    res_zero = counter.record_candidate_score("cand-zero", 0.0)
    assert res_zero.is_new_decision is True
    assert counter.distinct_decisions_count == 1

    # Non-finite scores (NaN, Inf) or boolean are NOT valid scores and MUST raise ValueError
    with pytest.raises(ValueError, match="finite"):
        counter.record_candidate_score("cand-nan", float("nan"))
    with pytest.raises(ValueError, match="finite"):
        counter.record_candidate_score("cand-inf", float("inf"))
    with pytest.raises(ValueError, match="finite"):
        counter.record_candidate_score("cand-bool", True)  # bool is not a float score

    # Alpha 0.0 vs invalid alpha
    assert family_wise_error_rate_independent(5, alpha=0.0) == 0.0
    assert bonferroni_union_bound(5, alpha=0.0) == 0.0

    with pytest.raises(ValueError, match=r"alpha must be in \[0\.0, 1\.0\]"):
        family_wise_error_rate_independent(5, alpha=-0.01)
    with pytest.raises(ValueError, match=r"alpha must be in \[0\.0, 1\.0\]"):
        family_wise_error_rate_independent(5, alpha=1.05)
    with pytest.raises(ValueError, match="finite float"):
        family_wise_error_rate_independent(5, alpha=float("nan"))
    with pytest.raises(ValueError, match="finite float"):
        family_wise_error_rate_independent(5, alpha=None)

    # Decision count m negative or non-int
    with pytest.raises(ValueError, match="non-negative integer"):
        family_wise_error_rate_independent(-1, alpha=0.05)
    with pytest.raises(ValueError, match="non-negative integer"):
        family_wise_error_rate_independent(2.5, alpha=0.05)


def test_adversarial_tamper_detection(tmp_path: Path):
    ledger_file = tmp_path / "tamper.jsonl"
    counter = SelectionReuseCounter(ledger_file)
    counter.record_candidate_score("cand-1", 0.5)
    counter.record_candidate_score("cand-2", 0.6)

    # Corrupt line 1 payload
    lines = ledger_file.read_text(encoding="utf-8").splitlines()
    event0 = json.loads(lines[0])
    event0["payload"]["score"] = 0.999  # adversarially tamper score without updating hash
    lines[0] = json.dumps(event0)
    ledger_file.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Reopening tampered ledger must raise LedgerIntegrityError
    with pytest.raises(LedgerIntegrityError, match="event hash mismatch"):
        SelectionReuseCounter(ledger_file)

    # Broken previous_event_sha256 chain
    ledger_file_chain = tmp_path / "tamper_chain.jsonl"
    counter_chain = SelectionReuseCounter(ledger_file_chain)
    counter_chain.record_candidate_score("cand-a", 0.1)
    counter_chain.record_candidate_score("cand-b", 0.2)

    lines_chain = ledger_file_chain.read_text(encoding="utf-8").splitlines()
    event1 = json.loads(lines_chain[1])
    event1["previous_event_sha256"] = "f" * 64  # broken chain pointer
    lines_chain[1] = json.dumps(event1)
    ledger_file_chain.write_text("\n".join(lines_chain) + "\n", encoding="utf-8")

    with pytest.raises(LedgerIntegrityError, match="hash chain broken"):
        SelectionReuseCounter(ledger_file_chain)


def test_protected_splits_and_paths_refused(tmp_path: Path):
    ledger_file = tmp_path / "protected_test.jsonl"
    ledger = SelectionReuseLedger(ledger_file)

    for forbidden in ["final_eval", "probe", "protected", "final-eval"]:
        with pytest.raises(ProtectedAccessError, match="refuses protected split"):
            ledger.record_decision(EVENT_CANDIDATE_SCORE, {"candidate_id": "c1"}, split=forbidden)

    # Reject non-selection split (e.g. development)
    with pytest.raises(ValueError, match="requires split='selection'"):
        ledger.record_decision(EVENT_CANDIDATE_SCORE, {"candidate_id": "c1"}, split="development")


def test_r28_knob_sweep_integration(tmp_path: Path):
    ledger_file = tmp_path / "r28_test.jsonl"
    counter = SelectionReuseCounter(ledger_file)

    synthetic_knob_result = {
        "schema": "r28-knob-sweep-result-v1",
        "measurement_label": "[host]",
        "grid_sha256": "0123456789abcdef" * 4,
        "split": "selection",
        "ranking_rule": "highest_mean_score_then_baseline_then_lexicographic_candidate_id",
        "winner_candidate_id": "candidate-b",
        "candidates": [
            {"candidate_id": "baseline", "is_baseline": True, "knobs": {}, "mean_score": 0.5},
            {"candidate_id": "candidate-b", "is_baseline": False, "knobs": {"sampling_temperature": 0.2}, "mean_score": 0.8},
        ],
    }

    # First ingestion
    ingest1 = counter.register_knob_sweep(synthetic_knob_result)
    assert ingest1["candidate_count"] == 2
    assert ingest1["new_candidate_decisions"] == 2
    assert ingest1["redisplayed_candidate_scores"] == 0
    assert ingest1["new_ranking_decision"] is True
    assert counter.distinct_decisions_count == 3  # 2 candidate scores + 1 ranking decision

    # Re-ingesting identical sweep result: all redisplays, counter does NOT increment!
    ingest2 = counter.register_knob_sweep(synthetic_knob_result)
    assert ingest2["new_candidate_decisions"] == 0
    assert ingest2["redisplayed_candidate_scores"] == 2
    assert ingest2["new_ranking_decision"] is False
    assert ingest2["ranking_redisplay"] is True
    assert counter.distinct_decisions_count == 3  # Unchanged!
    assert counter.redisplay_count == 3


def test_r30_edit_sweep_integration(tmp_path: Path):
    ledger_file = tmp_path / "r30_test.jsonl"
    counter = SelectionReuseCounter(ledger_file)

    synthetic_edit_result = {
        "protocol_sha256": "a" * 64,
        "suite_sha256": "b" * 64,
        "split": "selection",
        "selected_candidate_ids": ["cand-1"],
        "candidates": [
            {"candidate_id": "cand-0", "state_sha256": "c" * 64, "selection_gate": {"status": "fail"}},
            {"candidate_id": "cand-1", "state_sha256": "d" * 64, "selection_gate": {"status": "pass"}},
        ],
    }

    ingest = counter.register_edit_sweep(synthetic_edit_result)
    assert ingest["candidate_count"] == 2
    assert ingest["new_candidate_decisions"] == 2
    assert ingest["new_ranking_decision"] is True
    assert counter.distinct_decisions_count == 3

    # Idempotent re-ingestion
    ingest_dup = counter.register_edit_sweep(synthetic_edit_result)
    assert ingest_dup["new_candidate_decisions"] == 0
    assert ingest_dup["redisplayed_candidate_scores"] == 2
    assert counter.distinct_decisions_count == 3


def test_r46_paired_gate_integration(tmp_path: Path):
    ledger_file = tmp_path / "r46_test.jsonl"
    counter = SelectionReuseCounter(ledger_file)

    gate_result = PairedSelectionResult(
        status="pass",
        wins_b=7,
        losses_c=1,
        row_count=133,
        unscored_row_ids=(),
        one_sided_p_value=0.03515625,
        net_gain_rows=6,
        protocol_version="selection-paired-gate-v1",
        reason="passed",
    )

    res1 = counter.register_paired_gate(gate_result, candidate_a="model_base", candidate_b="model_edit")
    assert res1.is_new_decision is True
    assert counter.distinct_decisions_count == 1

    # Idempotent redisplay
    res2 = counter.register_paired_gate(gate_result, candidate_a="model_base", candidate_b="model_edit")
    assert res2.is_new_decision is False
    assert counter.distinct_decisions_count == 1
    assert counter.redisplay_count == 1


def test_r87_dream_trial_integration(tmp_path: Path):
    ledger_file = tmp_path / "r87_test.jsonl"
    counter = SelectionReuseCounter(ledger_file)

    trial_data = {
        "records": [
            {"batch_id": "batch-1", "status": "ok", "improvement": 0.12},
            {"batch_id": "batch-2", "status": "failed", "improvement": None},
        ],
        "ranking": ["batch-1", "batch-2"],
        "selected_batch_ids": ["batch-1"],
        "incumbent_fingerprint": "1234abcd" * 8,
    }

    ingest = counter.register_dream_trials(trial_data)
    assert ingest["batch_count"] == 2
    assert ingest["new_batch_decisions"] == 2
    assert ingest["new_ranking_decision"] is True
    assert counter.distinct_decisions_count == 3

    # Re-ingest is redisplay
    ingest2 = counter.register_dream_trials(trial_data)
    assert ingest2["new_batch_decisions"] == 0
    assert counter.distinct_decisions_count == 3


def test_r47_eval_lockout_join(tmp_path: Path):
    ledger_file = tmp_path / "selection.jsonl"
    counter = SelectionReuseCounter(ledger_file)

    # 1. Non-existent eval ledger
    join_empty = counter.join_with_eval_lockout(tmp_path / "nonexistent")
    assert join_empty["eval_ledger_found"] is False
    assert join_empty["high_reuse_warning"] is False

    # 2. Existing eval ledger with 1 reservation
    eval_dir = tmp_path / "eval_ledger"
    eval_dir.mkdir()
    events_file = eval_dir / "events.jsonl"
    event_entry = {
        "event": "final_eval_reserved",
        "candidate_key": "k1",
        "checkpoint_sha256": "0" * 64,
        "protocol_sha256": "1" * 64,
        "timestamp": "2026-11-13T12:00:00Z",
    }
    events_file.write_text(json.dumps(event_entry) + "\n", encoding="utf-8")

    # Record 25 decisions on selection to trigger high reuse heuristic (>= 20)
    for i in range(25):
        counter.record_candidate_score(f"cand-{i}", 0.5 + i * 0.01)

    join_res = counter.join_with_eval_lockout(eval_dir)
    assert join_res["eval_ledger_found"] is True
    assert join_res["final_eval_events_count"] == 1
    assert join_res["selection_distinct_decisions"] == 25
    assert join_res["high_reuse_warning"] is True
    assert "uncalibrated" in join_res["warning"]


def test_selection_summary_view_tracking(tmp_path: Path):
    ledger_file = tmp_path / "summary_test.jsonl"
    counter = SelectionReuseCounter(ledger_file)

    res1 = counter.record_selection_summary("dashboard_v1", ["c1", "c2"], metrics={"mean_acc": 0.88})
    assert res1.is_new_decision is True
    assert counter.distinct_decisions_count == 1

    # Exact redisplay of same summary view
    res2 = counter.record_selection_summary("dashboard_v1", ["c1", "c2"], metrics={"mean_acc": 0.88})
    assert res2.is_new_decision is False
    assert counter.distinct_decisions_count == 1
    assert counter.redisplay_count == 1


def test_cli_execution(tmp_path: Path, capsys):
    ledger_file = tmp_path / "cli_test.jsonl"

    # Status on empty ledger
    exit_code = main(["--ledger", str(ledger_file), "--status", "--json"])
    assert exit_code == 0
    captured = capsys.readouterr().out
    data = json.loads(captured)
    assert data["distinct_decisions_count"] == 0

    # Record summary via CLI
    exit_code = main(["--ledger", str(ledger_file), "--record-summary", "cli-summary-1"])
    assert exit_code == 0
    captured = capsys.readouterr().out
    assert "NEW DECISION" in captured

    # Redisplay summary via CLI
    exit_code = main(["--ledger", str(ledger_file), "--record-summary", "cli-summary-1"])
    assert exit_code == 0
    captured = capsys.readouterr().out
    assert "CACHED REDISPLAY" in captured

    # Risk report via CLI
    exit_code = main(["--ledger", str(ledger_file), "--risk", "--alpha", "0.05", "--json"])
    assert exit_code == 0
    captured = capsys.readouterr().out
    risk_data = json.loads(captured)
    assert risk_data["distinct_decisions_count"] == 1
    assert risk_data["illustrative_fwer_independent"] == pytest.approx(0.05)
