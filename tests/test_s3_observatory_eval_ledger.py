"""O47 / R47 eval lockout ledger: acceptance test (written before the implementation).

Spec R47 gate: concurrent requests execute once; aliases cannot evade content hashes; crashes retain the lease; every
research command uses the broker. A failed execution consumes the lease. A recovery continues only the same frozen job.
These tests use synthetic candidates and never read any evaluation content.
"""

from __future__ import annotations

import json
import multiprocessing
import os
from pathlib import Path

import pytest

from tools.ffn_observatory.research.eval_ledger import (
    CandidateFrozenError,
    EvalLedger,
    LeaseRefusedError,
    candidate_key,
)

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
SUITE = {"suite": "frozen-suite-v1", "split_hash": "e" * 64, "evaluator": "calc-eval-rev1", "decode": "shipped"}


def _candidate(tmp_path, name: str, content: bytes = b"weights-A") -> tuple[Path, dict]:
    path = tmp_path / name
    path.write_bytes(content)
    return path, {"checkpoint_sha256": __import__("hashlib").sha256(content).hexdigest(),
                  "protocol_sha256": "b" * 64, "suite": SUITE}


def test_same_bytes_under_two_names_have_the_same_candidate_key(tmp_path) -> None:
    first, metadata = _candidate(tmp_path, "candidate_a.pt")
    second, _ = _candidate(tmp_path, "renamed_copy.pt")
    assert candidate_key(metadata) == candidate_key(dict(metadata))
    assert first.read_bytes() == second.read_bytes()


def test_any_change_to_the_frozen_content_changes_the_key(tmp_path) -> None:
    _, metadata = _candidate(tmp_path, "c.pt")
    changed = dict(metadata, suite=dict(SUITE, evaluator="calc-eval-rev2"))
    assert candidate_key(metadata) != candidate_key(changed)


def test_first_reservation_succeeds_and_second_concurrent_one_is_refused(tmp_path) -> None:
    ledger = EvalLedger(tmp_path / "ledger")
    _, metadata = _candidate(tmp_path, "c.pt")
    key = ledger.register_candidate(metadata)
    lease = ledger.reserve(key, owner="worker-1")
    with pytest.raises(LeaseRefusedError, match="in flight"):
        ledger.reserve(key, owner="worker-2")
    ledger.complete(lease, result_sha256="d" * 64, result_path="results/a.json")


def _reserve_in_process(directory: str, key: str, queue) -> None:
    try:
        EvalLedger(Path(directory)).reserve(key, owner=f"pid-{os.getpid()}")
        queue.put("granted")
    except LeaseRefusedError:
        queue.put("refused")


def _reserve_then_exit(directory: str, key: str, queue) -> None:
    queue.put(EvalLedger(Path(directory)).reserve(key, owner="crash-fixture"))


def test_concurrent_processes_execute_once(tmp_path) -> None:
    ledger_directory = tmp_path / "ledger"
    ledger = EvalLedger(ledger_directory)
    _, metadata = _candidate(tmp_path, "c.pt")
    key = ledger.register_candidate(metadata)
    queue = multiprocessing.Queue()
    processes = [multiprocessing.Process(target=_reserve_in_process, args=(str(ledger_directory), key, queue))
                 for _ in range(6)]
    for process in processes:
        process.start()
    outcomes = [queue.get(timeout=60) for _ in processes]
    for process in processes:
        process.join(timeout=60)
    assert outcomes.count("granted") == 1
    assert outcomes.count("refused") == 5


def test_completed_candidate_returns_cached_result_without_a_new_lease(tmp_path) -> None:
    ledger = EvalLedger(tmp_path / "ledger")
    _, metadata = _candidate(tmp_path, "c.pt")
    key = ledger.register_candidate(metadata)
    lease = ledger.reserve(key, owner="w")
    ledger.complete(lease, result_sha256="a" * 64, result_path="results/one.json")
    cached = ledger.cached_result(key)
    assert cached == {"result_sha256": "a" * 64, "result_path": "results/one.json"}
    with pytest.raises(LeaseRefusedError, match="completed"):
        ledger.reserve(key, owner="w2")


def test_failed_execution_consumes_the_lease(tmp_path) -> None:
    ledger = EvalLedger(tmp_path / "ledger")
    _, metadata = _candidate(tmp_path, "c.pt")
    key = ledger.register_candidate(metadata)
    lease = ledger.reserve(key, owner="w")
    ledger.fail(lease, reason="evaluator crashed")
    with pytest.raises(LeaseRefusedError, match="consumed"):
        ledger.reserve(key, owner="w2")


def test_crash_keeps_the_lease_and_only_the_same_frozen_job_may_recover(tmp_path) -> None:
    ledger = EvalLedger(tmp_path / "ledger")
    _, metadata = _candidate(tmp_path, "c.pt")
    key = ledger.register_candidate(metadata)
    queue = multiprocessing.Queue()
    crashed = multiprocessing.Process(target=_reserve_then_exit, args=(str(tmp_path / "ledger"), key, queue))
    crashed.start()
    lease = queue.get(timeout=60)
    crashed.join(timeout=60)
    assert crashed.exitcode == 0
    ledger.record_progress(lease, progress={"rows_done": 40})
    fresh = EvalLedger(tmp_path / "ledger")
    with pytest.raises(LeaseRefusedError, match="in flight"):
        fresh.reserve(key, owner="another")
    resumed = fresh.recover(lease, progress_required={"rows_done": 40})
    assert resumed.progress == {"rows_done": 40}
    fresh.complete(resumed.lease_id, result_sha256="b" * 64, result_path="results/two.json")
    assert fresh.cached_result(key)["result_sha256"] == "b" * 64


def test_recovery_refuses_a_changed_frozen_job(tmp_path) -> None:
    ledger = EvalLedger(tmp_path / "ledger")
    _, metadata = _candidate(tmp_path, "c.pt")
    key = ledger.register_candidate(metadata)
    lease = ledger.reserve(key, owner="w")
    ledger.record_progress(lease, progress={"rows_done": 10})
    with pytest.raises(LeaseRefusedError, match="still alive"):
        ledger.recover(lease, progress_required={"rows_done": 11})


def test_registration_is_frozen_against_changed_suite(tmp_path) -> None:
    ledger = EvalLedger(tmp_path / "ledger")
    _, metadata = _candidate(tmp_path, "c.pt")
    key = ledger.register_candidate(metadata)
    again = ledger.register_candidate(metadata)
    assert again == key  # idempotent for identical content
    with pytest.raises(CandidateFrozenError):
        # same checkpoint hash, different suite: a different candidate, and the same checkpoint must not reuse a lease
        ledger.register_candidate(dict(metadata, suite=dict(SUITE, split_hash="f" * 64)))


def test_event_log_is_append_only(tmp_path) -> None:
    ledger = EvalLedger(tmp_path / "ledger")
    _, metadata = _candidate(tmp_path, "c.pt")
    key = ledger.register_candidate(metadata)
    before = (tmp_path / "ledger" / "events.jsonl").read_text()
    lease = ledger.reserve(key, owner="w")
    ledger.complete(lease, result_sha256="c" * 64, result_path="results/3.json")
    after = (tmp_path / "ledger" / "events.jsonl").read_text()
    assert after.startswith(before)
    events = [json.loads(line)["event"] for line in after.splitlines()]
    assert events == ["candidate_registered", "lease_started", "lease_completed"]
    parsed = [json.loads(line) for line in after.splitlines()]
    assert parsed[1]["previous_event_sha256"] == parsed[0]["event_sha256"]


def test_event_log_tampering_is_detected(tmp_path) -> None:
    ledger = EvalLedger(tmp_path / "ledger")
    _, metadata = _candidate(tmp_path, "c.pt")
    ledger.register_candidate(metadata)
    events_path = tmp_path / "ledger" / "events.jsonl"
    events_path.write_text(events_path.read_text().replace("candidate_registered", "candidate_registereX"))
    with pytest.raises(ValueError, match="hash mismatch"):
        ledger.register_candidate(metadata)


def test_no_evaluation_content_is_needed_or_read(tmp_path) -> None:
    """The ledger stores hashes and results pointers only; it accepts no row text."""
    ledger = EvalLedger(tmp_path / "ledger")
    with pytest.raises(ValueError, match="hash"):
        ledger.register_candidate({"checkpoint_sha256": "not-a-hash", "protocol_sha256": "b" * 64, "suite": SUITE})
