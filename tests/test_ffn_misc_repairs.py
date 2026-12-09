"""Unit tests for FIXMISC repairs: I05 compare, F01 fingerprint negative, R96 whitelist, R125 reconciliation."""

from __future__ import annotations

import json
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

from tools.f96_injection_parity import (
    WHITELIST_VERSION,
    audit_rows,
    compare_row,
    is_whitelisted_difference,
)
from tools.ffn_observatory.compare import compare_runs
from tools.ffn_observatory.identity import BankTopology, ModelTopology
from tools.ffn_observatory.research.teacher_browser import (
    ReconciliationError,
    TeacherBrowserConfig,
    browse_teacher_records,
    reconcile_with_selected_run,
)

# ==============================================================================
# F01: Topology fingerprint negative tests
# ==============================================================================

def test_f01_changed_bank_width_changes_topology_fingerprint() -> None:
    """Negative test: changing neuron_count (bank width) must change topology_sha256."""
    bank_64 = BankTopology("layer:0/routed:0", 0, "routed", 0, 64)
    bank_128 = BankTopology("layer:0/routed:0", 0, "routed", 0, 128)

    top_64 = ModelTopology("model-fp-v1", (bank_64,))
    top_128 = ModelTopology("model-fp-v1", (bank_128,))

    hash_64 = top_64.topology_sha256()
    hash_128 = top_128.topology_sha256()

    assert hash_64 != hash_128, "Fingerprint collision: changed bank width did not change hash"

    # Independently verify against brute-force canonical JSON hashing
    raw_64 = json.dumps(top_64.to_dict(), sort_keys=True, separators=(",", ":")).encode("utf-8")
    raw_128 = json.dumps(top_128.to_dict(), sort_keys=True, separators=(",", ":")).encode("utf-8")
    assert raw_64 != raw_128


def test_f01_adversarial_and_zero_width_cases() -> None:
    """Adversarial/negative cases: zero or negative bank width must be rejected."""
    # Zero width: rejected (null vs zero: a bank must have at least one neuron)
    with pytest.raises(ValueError, match="at least one neuron"):
        BankTopology("layer:0/routed:0", 0, "routed", 0, 0)

    # Negative width: rejected
    with pytest.raises(ValueError, match="nonnegative integer"):
        BankTopology("layer:0/routed:0", 0, "routed", 0, -1)

    # Non-integer width: rejected
    with pytest.raises(ValueError, match="nonnegative integer"):
        BankTopology("layer:0/routed:0", 0, "routed", 0, 64.5)  # type: ignore[arg-type]


# ==============================================================================
# I05: Identical-checkpoint zero-integer-delta & unconfounded corpus-only mismatch
# ==============================================================================

def _create_synthetic_run(
    path: Path,
    run_id: str,
    *,
    corpus_sha: str = "corpus-abc",
    tok_sha: str = "tok-123",
    bank_opportunities: int = 10,
    neuron_counts: list[int] | None = None,
) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    manifest = {
        "run_id": run_id,
        "adapter": {"adapter_id": "stage3-sequence", "version": 1, "semantics": "relu2-topk-quantized"},
        "stage": "stage3",
        "scope": "teacher_forced_corpus",
        "provenance": {"corpus_sha256": corpus_sha, "tokenizer_sha256": tok_sha},
    }
    (path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    db = sqlite3.connect(path / "stats.sqlite")
    db.executescript("""
      CREATE TABLE runs(run_id TEXT, epsilon REAL, metadata_json TEXT);
      CREATE TABLE banks(bank_identifier TEXT, layer_index INTEGER, bank_kind TEXT, expert_index INTEGER,
                         neuron_count INTEGER, bank_opportunities INTEGER, stage_capabilities_json TEXT, quantization_json TEXT);
      CREATE TABLE layer_stats(layer_index INTEGER, opportunities INTEGER);
      CREATE TABLE neuron_stats(bank_identifier TEXT, neuron_index INTEGER, finite_count INTEGER, nonfinite_count INTEGER,
        activation_count INTEGER, positive_count INTEGER, negative_count INTEGER, zero_count INTEGER, sum_abs REAL,
        active_sum REAL, active_abs_sum REAL, mean REAL, m2 REAL, minimum REAL, maximum REAL);
    """)
    db.execute("INSERT INTO runs VALUES (?, 0.0, '{}')", (run_id,))
    counts = neuron_counts if neuron_counts is not None else [4, 7]
    db.execute(
        "INSERT INTO banks VALUES ('layer:0/routed:0', 0, 'routed', 0, ?, ?, NULL, NULL)",
        (len(counts), bank_opportunities),
    )
    db.execute("INSERT INTO layer_stats VALUES (0, 20)")
    for idx, cnt in enumerate(counts):
        db.execute(
            "INSERT INTO neuron_stats VALUES ('layer:0/routed:0', ?, 20, 0, ?, ?, 0, ?, ?, ?, ?, ?, 0.0, ?, 0.0)",
            (idx, cnt, cnt, 20 - cnt, float(cnt), float(cnt), float(cnt), float(cnt) / 20.0, float(cnt)),
        )
    db.commit()
    db.close()
    return path


def test_i05_identical_checkpoint_zero_integer_delta(tmp_path: Path) -> None:
    """Comparing identical runs must yield exact integer delta 0 for count metrics and 0.0 for rates."""
    run_a = _create_synthetic_run(tmp_path / "run_a", "run_a", neuron_counts=[3, 8])
    run_b = _create_synthetic_run(tmp_path / "run_b", "run_b", neuron_counts=[3, 8])

    result = compare_runs(run_a, run_b)
    assert result["compatibility"]["compatible"] is True
    assert result["compatibility"]["topology_matches"] is True
    assert result["controlled_comparison"] is True

    bank = result["banks"][0]
    for neuron in bank["neurons"]:
        assert neuron["paired"] is True
        deltas = neuron["deltas"]

        # Exact integer zero delta check (must be int 0, not float or missing)
        assert deltas["activation_count"] == 0
        assert isinstance(deltas["activation_count"], int)

        # Rate and moment deltas must be exactly 0.0
        assert deltas["conditional_rate"] == 0.0
        assert deltas["global_rate"] == 0.0
        assert deltas["mean"] == 0.0


def test_i05_unconfounded_corpus_only_mismatch(tmp_path: Path) -> None:
    """Corpus mismatch with perfectly identical bank topology must flag controlled_comparison=False without bank errors."""
    run_corpus1 = _create_synthetic_run(tmp_path / "c1", "c1", corpus_sha="sha_corpus_alpha")
    run_corpus2 = _create_synthetic_run(tmp_path / "c2", "c2", corpus_sha="sha_corpus_beta")

    result = compare_runs(run_corpus1, run_corpus2)

    # Topology and semantics MUST match cleanly (not confounded by missing or altered banks)
    assert result["compatibility"]["compatible"] is True
    assert result["compatibility"]["topology_matches"] is True
    assert result["compatibility"]["missing_left_banks"] == []
    assert result["compatibility"]["missing_right_banks"] == []
    assert result["compatibility"]["mismatched_banks"] == []
    assert result["compatibility"]["semantic_mismatches"] == []

    # But controlled_comparison MUST be False because of corpus mismatch
    assert result["controlled_comparison"] is False

    # The bank itself remains compatible and neurons are paired
    bank = result["banks"][0]
    assert bank["compatible"] is True
    assert bank["neurons"][0]["paired"] is True


def test_i05_null_versus_zero_unobserved_neuron_delta(tmp_path: Path) -> None:
    """Null vs zero: an unrouted bank (0 opportunities) yields None conditional_rate delta, not 0.0."""
    run_a = _create_synthetic_run(tmp_path / "u_a", "u_a", bank_opportunities=0, neuron_counts=[0, 0])
    run_b = _create_synthetic_run(tmp_path / "u_b", "u_b", bank_opportunities=0, neuron_counts=[0, 0])

    result = compare_runs(run_a, run_b)
    bank = result["banks"][0]
    # Because bank_opportunities == 0, neuron is NOT paired for deltas (paired requires opportunities > 0)
    assert bank["neurons"][0]["paired"] is False
    assert bank["neurons"][0]["deltas"] == {}
    # Left and right conditional rates are None (null), not 0.0
    assert bank["neurons"][0]["left"]["conditional_rate"] is None
    assert bank["neurons"][0]["right"]["conditional_rate"] is None


# ==============================================================================
# R96: Injection parity versioned whitelist and CLI test
# ==============================================================================

class _ParityStubProcessor:
    def encode(self, text: str, out_type: type = int) -> list[int]:
        if text == "42":
            return [929, 984, 982]
        if text == "ERR":
            return [929, 999]
        return [ord(c) for c in text]


def _make_conversation(reply_text: str) -> dict:
    return {
        "style": "normal",
        "category": "math",
        "turns": [
            {"role": "user", "text": "What is 40 + 2?"},
            {"role": "bot", "text": reply_text},
        ],
    }


def test_r96_versioned_whitelist_identifies_intentional_929() -> None:
    """The versioned whitelist classifies leading-929 before calc result as intentional."""
    processor = _ParityStubProcessor()
    # Matching row (no calc)
    row_no_calc = _make_conversation("The answer is forty-two.")
    # Row with calc result
    row_calc = _make_conversation("Let me compute: <calc>40+2</calc>42")

    rep_calc = compare_row(row_calc, processor, 0)
    assert len(rep_calc["differences"]) == 1
    diff = rep_calc["differences"][0]

    assert is_whitelisted_difference(diff, whitelist_version=WHITELIST_VERSION) is True

    summary = audit_rows([row_no_calc, row_calc], processor, whitelist_version=WHITELIST_VERSION)
    assert summary["whitelist_version"] == WHITELIST_VERSION
    assert summary["counts"]["rows"] == 2
    assert summary["counts"]["rows_with_intentional_difference"] == 1
    assert summary["counts"]["rows_with_unintentional_difference"] == 0
    assert summary["token_denominators"]["intentional_differences"] == 1
    assert summary["token_denominators"]["unintentional_differences"] == 0
    assert summary["is_parity_clean"] is True


def test_r96_unexpected_difference_fails_whitelist() -> None:
    """Negative/adversarial test: an unexpected difference is flagged as unintentional."""
    fake_diff = {
        "index": 10,
        "status": "differs",
        "training_token_id": 123,
        "runtime_token_id": 456,
        "classification": "unexplained_difference",
    }
    assert is_whitelisted_difference(fake_diff, whitelist_version=WHITELIST_VERSION) is False

    with pytest.raises(ValueError, match="unknown whitelist_version"):
        is_whitelisted_difference(fake_diff, whitelist_version="nonexistent-v999")


def test_r96_corpus_level_cli_execution(tmp_path: Path) -> None:
    """CLI test: python -m tools.f96_injection_parity runs on a corpus file and outputs valid markdown and json."""
    corpus_file = tmp_path / "sample_corpus.jsonl"
    out_md = tmp_path / "report.md"

    rows = [
        _make_conversation("Simple response without tool."),
        _make_conversation("Calculate: <calc>40+2</calc>42"),
    ]
    corpus_file.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    cmd = [
        sys.executable,
        "-m",
        "tools.f96_injection_parity",
        str(corpus_file),
        "--output",
        str(out_md),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"CLI exited with {proc.returncode}: {proc.stderr}"

    # Verify stdout JSON
    stdout_json = json.loads(proc.stdout)
    assert "counts" in stdout_json
    assert "token_denominators" in stdout_json
    assert "whitelist_version" in stdout_json
    assert stdout_json["counts"]["rows"] == 2

    # Verify markdown file
    md_content = out_md.read_text(encoding="utf-8")
    assert "# R1′ training/runtime injection parity" in md_content
    assert WHITELIST_VERSION in md_content


# ==============================================================================
# R125: Teacher failure/confidence browser real run reconciliation
# ==============================================================================

def _make_teacher_record(row_id: str, split: str, correct: bool, margin: float, checkpoint: str = "t_chk_1") -> dict:
    return {
        "row_id": row_id,
        "split": split,
        "checkpoint": checkpoint,
        "decode_mode": "greedy_shipped",
        "gold": "1",
        "produced": "1" if correct else "2",
        "correct": correct,
        "margin": margin,
        "evaluator_evidence": {"evaluator": "calc-fixture-v1", "correct": correct},
    }


def test_r125_reconcile_saved_counts_with_selected_run() -> None:
    """Saved counts reconcile against the aggregate totals recorded in the selected run."""
    config = TeacherBrowserConfig(low_margin_threshold=0.5, margin_definition="logit_gap_top1_top2")

    records = [
        _make_teacher_record("r1", "train", True, 2.0),
        _make_teacher_record("r2", "train", False, 0.1),  # miss and low-margin
        _make_teacher_record("r3", "selection", True, 0.2),  # correct but low-margin
        _make_teacher_record("r4", "selection", False, 1.5),  # miss but not low-margin
    ]

    selected_run = {
        "run_id": "eval_run_001",
        "checkpoint": "t_chk_1",
        "total_rows": 4,
        "misses": 2,
        "correct": 2,
        "by_split": {
            "train": {"rows": 2, "misses": 1},
            "selection": {"rows": 2, "misses": 1},
        },
    }

    reconciliation = reconcile_with_selected_run(selected_run, records, config=config, raise_on_mismatch=True)
    assert reconciliation["reconciled"] is True
    assert reconciliation["discrepancies"] == []
    assert reconciliation["summary"]["misses"] == 2
    assert reconciliation["summary"]["correct"] == 2
    assert reconciliation["summary"]["total"] == 4

    # Integrated into browse_teacher_records
    page = browse_teacher_records(records, config=config, page=1, page_size=10, selected_run=selected_run)
    assert "reconciliation" in page
    assert page["reconciliation"]["reconciled"] is True


def test_r125_reconciliation_negative_and_adversarial_cases() -> None:
    """Adversarial/negative cases: mismatched miss counts, total row discrepancies, or wrong checkpoint."""
    config = TeacherBrowserConfig(low_margin_threshold=0.5, margin_definition="logit_gap_top1_top2")

    records = [
        _make_teacher_record("r1", "train", True, 2.0, checkpoint="t_chk_1"),
        _make_teacher_record("r2", "train", False, 0.1, checkpoint="t_chk_1"),
    ]

    # Mismatched misses: run claims 3 misses, records only have 1
    bad_misses_run = {
        "run_id": "eval_bad_misses",
        "checkpoint": "t_chk_1",
        "total_rows": 2,
        "misses": 3,
        "correct": 0,
    }
    rec_mismatch = reconcile_with_selected_run(bad_misses_run, records, config=config, raise_on_mismatch=False)
    assert rec_mismatch["reconciled"] is False
    assert any("misses" in d for d in rec_mismatch["discrepancies"])

    with pytest.raises(ReconciliationError, match="misses"):
        reconcile_with_selected_run(bad_misses_run, records, config=config, raise_on_mismatch=True)

    # Checkpoint mismatch
    bad_checkpoint_run = {
        "run_id": "eval_bad_chk",
        "checkpoint": "different_checkpoint",
        "total_rows": 2,
        "misses": 1,
        "correct": 1,
    }
    rec_chk = reconcile_with_selected_run(bad_checkpoint_run, records, config=config)
    assert rec_chk["reconciled"] is False
    assert any("checkpoint" in d for d in rec_chk["discrepancies"])


def test_r125_null_versus_zero_misses_reconciliation() -> None:
    """Null vs zero: 0 misses (all correct) is an exact integer zero, reconciles cleanly with run declaring 0 misses."""
    config = TeacherBrowserConfig(low_margin_threshold=0.5, margin_definition="logit_gap_top1_top2")

    clean_records = [
        _make_teacher_record("c1", "train", True, 2.0),
        _make_teacher_record("c2", "train", True, 1.5),
    ]

    run_zero_misses = {
        "run_id": "eval_perfect",
        "checkpoint": "t_chk_1",
        "total_rows": 2,
        "misses": 0,
        "correct": 2,
    }
    res = reconcile_with_selected_run(run_zero_misses, clean_records, config=config)
    assert res["reconciled"] is True
    assert res["summary"]["misses"] == 0
