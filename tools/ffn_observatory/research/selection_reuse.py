"""Selection reuse counter (R56) [host].

Tracks candidate scores, ranking decisions, threshold searches, and human-visible
selection summaries evaluated on the 133-row selection split. Distinguishes new decisions
from cached redisplays: cached redisplays do not increment the decision reuse counter;
new decisions do. Events are persisted across restarts in an append-only, tamper-evident
ledger with cross-process file locking.

Offers illustrative false-positive calculations such as 1 - (1 - alpha)^m under labelled
independent-test assumptions and Bonferroni union bounds as bounds. Discloses explicitly
that adaptive correlated searches do not have a reliable universal corrected p-value
from count alone.

Integrates with R28 (knob sweeps), R30 (edit sweeps), R46 (paired gates), and R47
(eval lockout ledger).
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
import os
import re
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

RESULT_LABEL = "[host]"
SELECTION_ROW_COUNT = 133
SELECTION_SPLIT = "selection"

EVENT_CANDIDATE_SCORE = "candidate_score"
EVENT_RANKING_DECISION = "ranking_decision"
EVENT_THRESHOLD_SEARCH = "threshold_search"
EVENT_SELECTION_SUMMARY = "selection_summary"

VALID_EVENT_TYPES = frozenset({
    EVENT_CANDIDATE_SCORE,
    EVENT_RANKING_DECISION,
    EVENT_THRESHOLD_SEARCH,
    EVENT_SELECTION_SUMMARY,
})

PROTECTED_MARKERS = ("final_eval", "final-eval", "finaleval", "protected", "probe")
_HEX64 = re.compile(r"^[0-9a-f]{64}$")

ASSUMPTION_INDEPENDENT = (
    "Assumes all m tests/decisions are statistically independent. "
    "UNDERSTATES false-positive risk under adaptive, iterative search on the same 133 selection rows."
)
ASSUMPTION_UNION_BOUND = (
    "Bonferroni worst-case upper bound: min(1.0, m * alpha). "
    "Valid under arbitrary correlation, but conservative and not a calibrated significance level."
)
ADAPTIVE_WARNING = (
    "Adaptive correlated searches do not have a reliable universal corrected p-value from count alone. "
    "Selection reuse degrades nominal significance. Unbiased confirmatory evaluation requires "
    "the held-out 150-row final eval split (R47)."
)


class LedgerIntegrityError(RuntimeError):
    """The selection reuse ledger hash chain is broken or event data was tampered with."""


class ProtectedAccessError(PermissionError):
    """Protected split or path access was attempted through the selection reuse counter."""


def _canonical_bytes(value: Any) -> bytes:
    """Deterministic JSON serialization for canonical hashing."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def _reject_protected(split: str, path: str | Path | None = None) -> None:
    """Conservatively reject protected splits or paths."""
    split_norm = split.lower().strip()
    if split_norm in {"final_eval", "final-eval", "finaleval", "protected", "probe", "frozen_probe"}:
        raise ProtectedAccessError(f"R56 selection reuse counter refuses protected split: {split!r}")
    if path is not None:
        norm_path = str(path).replace("\\", "/").lower()
        parts = norm_path.split("/")
        if any(marker in part for marker in PROTECTED_MARKERS for part in parts):
            raise ProtectedAccessError(f"R56 refuses protected path before open: {path}")


def compute_decision_fingerprint(
    event_type: str,
    payload: Mapping[str, Any],
    *,
    split: str = SELECTION_SPLIT,
    row_count: int = SELECTION_ROW_COUNT,
) -> str:
    """Compute deterministic SHA-256 fingerprint for a decision payload."""
    if event_type not in VALID_EVENT_TYPES:
        raise ValueError(f"invalid event_type {event_type!r}; expected one of {sorted(VALID_EVENT_TYPES)}")
    if split != SELECTION_SPLIT:
        _reject_protected(split)
        raise ValueError(f"R56 selection reuse counter requires split={SELECTION_SPLIT!r}, got {split!r}")
    if type(row_count) is not int or row_count < 0:
        raise ValueError(f"row_count must be a non-negative integer, got {row_count!r}")

    normalized = {
        "event_type": event_type,
        "payload": payload,
        "row_count": row_count,
        "split": split,
    }
    return hashlib.sha256(_canonical_bytes(normalized)).hexdigest()


def family_wise_error_rate_independent(m: int, alpha: float = 0.05) -> float:
    """Illustrative false-positive probability under independence: 1 - (1 - alpha)^m.

    Note: This assumption is violated under adaptive reuse and understates risk.
    """
    if type(m) is not int or m < 0:
        raise ValueError(f"decision count m must be a non-negative integer, got {m!r}")
    if isinstance(alpha, bool) or not isinstance(alpha, (int, float)) or not math.isfinite(alpha):
        raise ValueError(f"alpha must be a finite float, got {alpha!r}")
    if not 0.0 <= alpha <= 1.0:
        raise ValueError(f"alpha must be in [0.0, 1.0], got {alpha}")
    if m == 0 or alpha == 0.0:
        return 0.0
    if alpha == 1.0:
        return 1.0
    return 1.0 - (1.0 - alpha) ** m


def bonferroni_union_bound(m: int, alpha: float = 0.05) -> float:
    """Illustrative Bonferroni union bound: min(1.0, m * alpha).

    Note: Holds under arbitrary dependence, but is not a calibrated adaptive p-value.
    """
    if type(m) is not int or m < 0:
        raise ValueError(f"decision count m must be a non-negative integer, got {m!r}")
    if isinstance(alpha, bool) or not isinstance(alpha, (int, float)) or not math.isfinite(alpha):
        raise ValueError(f"alpha must be a finite float, got {alpha!r}")
    if not 0.0 <= alpha <= 1.0:
        raise ValueError(f"alpha must be in [0.0, 1.0], got {alpha}")
    if m == 0 or alpha == 0.0:
        return 0.0
    return min(1.0, float(m * alpha))


@dataclass(frozen=True)
class SelectionRiskReport:
    """Risk summary disclosing assumptions and bounds."""

    measurement_label: str
    split: str
    selection_row_count: int
    total_events: int
    distinct_decisions_count: int
    redisplay_count: int
    decisions_by_type: dict[str, int]
    alpha: float
    illustrative_fwer_independent: float
    bonferroni_union_bound: float
    assumptions: dict[str, str]
    adaptive_warning: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def assess_selection_risk(
    distinct_decisions_count: int,
    *,
    total_events: int | None = None,
    redisplay_count: int | None = None,
    decisions_by_type: Mapping[str, int] | None = None,
    alpha: float = 0.05,
    row_count: int = SELECTION_ROW_COUNT,
) -> SelectionRiskReport:
    """Generate risk assessment report disclosing bounds and assumptions."""
    if decisions_by_type is None:
        decisions_by_type = {}
    if total_events is None:
        total_events = distinct_decisions_count + (redisplay_count or 0)
    if redisplay_count is None:
        redisplay_count = total_events - distinct_decisions_count

    fwer = family_wise_error_rate_independent(distinct_decisions_count, alpha=alpha)
    union_bnd = bonferroni_union_bound(distinct_decisions_count, alpha=alpha)

    return SelectionRiskReport(
        measurement_label=RESULT_LABEL,
        split=SELECTION_SPLIT,
        selection_row_count=row_count,
        total_events=total_events,
        distinct_decisions_count=distinct_decisions_count,
        redisplay_count=redisplay_count,
        decisions_by_type=dict(decisions_by_type),
        alpha=float(alpha),
        illustrative_fwer_independent=fwer,
        bonferroni_union_bound=union_bnd,
        assumptions={
            "fwer_independent": ASSUMPTION_INDEPENDENT,
            "bonferroni_union_bound": ASSUMPTION_UNION_BOUND,
        },
        adaptive_warning=ADAPTIVE_WARNING,
    )


@dataclass(frozen=True)
class RecordResult:
    """Result of registering an event with the counter."""

    is_new_decision: bool
    event_type: str
    decision_fingerprint: str
    distinct_decisions_count: int
    redisplay_count: int
    total_events: int
    event_id: str
    timestamp: str


class SelectionReuseLedger:
    """Append-only, hash-chained persistent ledger for selection reuse events.

    Distinguishes new decisions from redisplays. Survives restarts and concurrent processes.
    """

    def __init__(self, ledger_path: str | Path) -> None:
        self.path = Path(ledger_path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.lock_path = self.path.with_suffix(self.path.suffix + ".lock")
        self._replay_and_verify()

    def _replay_and_verify(self) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        """Verify ledger integrity on disk and return current counts and events."""
        if not self.path.exists():
            return {
                "distinct_decisions": 0,
                "redisplays": 0,
                "by_type": {t: 0 for t in VALID_EVENT_TYPES},
                "seen_fingerprints": set(),
            }, []

        events: list[dict[str, Any]] = []
        seen_fingerprints: set[str] = set()
        distinct_decisions = 0
        redisplays = 0
        by_type = {t: 0 for t in VALID_EVENT_TYPES}

        previous_hash = "0" * 64
        with self.path.open("r", encoding="utf-8") as handle:
            for line_no, line in enumerate(handle, start=1):
                line = line.strip()
                if not line:
                    continue
                try:
                    event = json.loads(line)
                except Exception as err:
                    raise LedgerIntegrityError(f"malformed JSON at line {line_no}: {err}") from err

                stored_hash = event.pop("event_sha256", None)
                if event.get("previous_event_sha256") != previous_hash:
                    raise LedgerIntegrityError(
                        f"hash chain broken at line {line_no}: expected previous {previous_hash}, "
                        f"got {event.get('previous_event_sha256')}"
                    )
                computed_hash = hashlib.sha256(_canonical_bytes(event)).hexdigest()
                if stored_hash != computed_hash:
                    raise LedgerIntegrityError(
                        f"event hash mismatch at line {line_no}: expected {computed_hash}, got {stored_hash}"
                    )
                event["event_sha256"] = stored_hash
                previous_hash = stored_hash
                events.append(event)

                fp = event["decision_fingerprint"]
                if event["is_redisplay"]:
                    redisplays += 1
                else:
                    if fp in seen_fingerprints:
                        raise LedgerIntegrityError(f"duplicate new decision for fingerprint {fp} at line {line_no}")
                    distinct_decisions += 1
                    seen_fingerprints.add(fp)
                    ev_type = event.get("event_type")
                    if ev_type in by_type:
                        by_type[ev_type] += 1

        state = {
            "distinct_decisions": distinct_decisions,
            "redisplays": redisplays,
            "by_type": by_type,
            "seen_fingerprints": seen_fingerprints,
            "last_event_sha256": previous_hash,
        }
        return state, events

    def record_decision(
        self,
        event_type: str,
        payload: Mapping[str, Any],
        *,
        split: str = SELECTION_SPLIT,
        row_count: int = SELECTION_ROW_COUNT,
        metadata: Mapping[str, Any] | None = None,
    ) -> RecordResult:
        """Record a selection evaluation event.

        If the decision fingerprint has been recorded previously, it is flagged as
        is_redisplay=True and the distinct decision count is NOT incremented.
        """
        _reject_protected(split)
        fp = compute_decision_fingerprint(event_type, payload, split=split, row_count=row_count)
        now_iso = datetime.now(UTC).isoformat()
        event_id = str(uuid.uuid4())

        with self.lock_path.open("a+") as lock_file:
            fcntl.flock(lock_file, fcntl.LOCK_EX)
            try:
                state, _ = self._replay_and_verify()
                seen = state["seen_fingerprints"]
                prev_hash = state.get("last_event_sha256", "0" * 64)

                is_redisplay = fp in seen
                if is_redisplay:
                    is_new_decision = False
                    new_distinct = state["distinct_decisions"]
                    new_redisplays = state["redisplays"] + 1
                    by_type = state["by_type"]
                else:
                    is_new_decision = True
                    new_distinct = state["distinct_decisions"] + 1
                    new_redisplays = state["redisplays"]
                    by_type = state["by_type"]
                    by_type[event_type] = by_type.get(event_type, 0) + 1

                event_dict: dict[str, Any] = {
                    "event_id": event_id,
                    "event_name": "selection_redisplay" if is_redisplay else "selection_decision",
                    "event_type": event_type,
                    "decision_fingerprint": fp,
                    "is_redisplay": is_redisplay,
                    "split": split,
                    "row_count": row_count,
                    "payload": payload,
                    "metadata": dict(metadata or {}),
                    "timestamp": now_iso,
                    "previous_event_sha256": prev_hash,
                }
                event_hash = hashlib.sha256(_canonical_bytes(event_dict)).hexdigest()
                event_dict["event_sha256"] = event_hash

                with self.path.open("a", encoding="utf-8") as out:
                    out.write(json.dumps(event_dict, sort_keys=True) + "\n")
                    out.flush()
                    os.fsync(out.fileno())

                total = new_distinct + new_redisplays
                return RecordResult(
                    is_new_decision=is_new_decision,
                    event_type=event_type,
                    decision_fingerprint=fp,
                    distinct_decisions_count=new_distinct,
                    redisplay_count=new_redisplays,
                    total_events=total,
                    event_id=event_id,
                    timestamp=now_iso,
                )
            finally:
                fcntl.flock(lock_file, fcntl.LOCK_UN)

    def summary(self) -> dict[str, Any]:
        """Return counts and state without mutating the ledger."""
        state, _ = self._replay_and_verify()
        return {
            "measurement_label": RESULT_LABEL,
            "split": SELECTION_SPLIT,
            "selection_row_count": SELECTION_ROW_COUNT,
            "distinct_decisions_count": state["distinct_decisions"],
            "redisplay_count": state["redisplays"],
            "total_events": state["distinct_decisions"] + state["redisplays"],
            "decisions_by_type": state["by_type"],
        }

    def risk_report(self, alpha: float = 0.05) -> SelectionRiskReport:
        """Produce risk report from current ledger counts."""
        summ = self.summary()
        return assess_selection_risk(
            distinct_decisions_count=summ["distinct_decisions_count"],
            total_events=summ["total_events"],
            redisplay_count=summ["redisplay_count"],
            decisions_by_type=summ["decisions_by_type"],
            alpha=alpha,
            row_count=summ["selection_row_count"],
        )


class SelectionReuseCounter:
    """Convenience facade managing a SelectionReuseLedger and feature integrations."""

    def __init__(self, ledger_path: str | Path) -> None:
        self.ledger = SelectionReuseLedger(ledger_path)

    @property
    def distinct_decisions_count(self) -> int:
        return self.ledger.summary()["distinct_decisions_count"]

    @property
    def redisplay_count(self) -> int:
        return self.ledger.summary()["redisplay_count"]

    @property
    def total_events(self) -> int:
        return self.ledger.summary()["total_events"]

    def record_candidate_score(
        self,
        candidate_id: str,
        score: float,
        *,
        metadata: Mapping[str, Any] | None = None,
        config: Mapping[str, Any] | None = None,
    ) -> RecordResult:
        """Record candidate score event on selection split."""
        if isinstance(score, bool) or not isinstance(score, (int, float)) or not math.isfinite(score):
            raise ValueError(f"score must be a finite number, got {score!r}")
        payload = {
            "candidate_id": str(candidate_id),
            "score": float(score),
            "config": dict(config or {}),
        }
        return self.ledger.record_decision(EVENT_CANDIDATE_SCORE, payload, metadata=metadata)

    def record_ranking_decision(
        self,
        winner_id: str,
        ranking: Sequence[str],
        *,
        rule: str = "highest_score",
        metadata: Mapping[str, Any] | None = None,
    ) -> RecordResult:
        """Record ranking decision event among candidates."""
        if not ranking:
            raise ValueError("ranking candidate list cannot be empty")
        payload = {
            "winner_id": str(winner_id),
            "ranking": list(ranking),
            "ranking_rule": str(rule),
        }
        return self.ledger.record_decision(EVENT_RANKING_DECISION, payload, metadata=metadata)

    def record_threshold_search(
        self,
        parameter_name: str,
        searched_values: Sequence[Any],
        chosen_threshold: Any,
        *,
        objective: str = "selection_score",
        metadata: Mapping[str, Any] | None = None,
    ) -> RecordResult:
        """Record threshold search or hyperparameter sweep decision."""
        payload = {
            "parameter_name": str(parameter_name),
            "searched_values": list(searched_values),
            "chosen_threshold": chosen_threshold,
            "objective": str(objective),
        }
        return self.ledger.record_decision(EVENT_THRESHOLD_SEARCH, payload, metadata=metadata)

    def record_selection_summary(
        self,
        summary_id: str,
        displayed_candidate_ids: Sequence[str],
        *,
        view_name: str = "selection_dashboard",
        metrics: Mapping[str, Any] | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> RecordResult:
        """Record human-visible selection summary or dashboard presentation."""
        payload = {
            "summary_id": str(summary_id),
            "displayed_candidate_ids": sorted(displayed_candidate_ids),
            "view_name": str(view_name),
            "metrics": dict(metrics or {}),
        }
        return self.ledger.record_decision(EVENT_SELECTION_SUMMARY, payload, metadata=metadata)

    def register_knob_sweep(self, sweep_result: Mapping[str, Any]) -> dict[str, Any]:
        """Ingest R28 inference knob sweep results and register candidate scores and ranking."""
        if not isinstance(sweep_result, Mapping):
            raise TypeError("sweep_result must be a mapping")
        split = sweep_result.get("split", SELECTION_SPLIT)
        _reject_protected(split)
        if split != SELECTION_SPLIT:
            raise ValueError(f"R56 registers selection sweeps, got split {split!r}")

        grid_sha256 = sweep_result.get("grid_sha256", "")
        ranking_rule = sweep_result.get("ranking_rule", "")
        winner = sweep_result.get("winner_candidate_id", "")
        candidates = sweep_result.get("candidates", [])

        candidate_results: list[RecordResult] = []
        for cand in candidates:
            cand_id = cand["candidate_id"]
            mean_score = cand.get("mean_score", 0.0)
            knobs = cand.get("knobs", {})
            res = self.ledger.record_decision(
                EVENT_CANDIDATE_SCORE,
                {
                    "candidate_id": cand_id,
                    "grid_sha256": grid_sha256,
                    "knobs": knobs,
                    "mean_score": float(mean_score),
                },
                metadata={"origin": "R28_knob_sweep", "grid_sha256": grid_sha256},
            )
            candidate_results.append(res)

        ranking_res = self.ledger.record_decision(
            EVENT_RANKING_DECISION,
            {
                "grid_sha256": grid_sha256,
                "ranking_rule": ranking_rule,
                "winner_id": winner,
                "candidate_ids": [c["candidate_id"] for c in candidates],
            },
            metadata={"origin": "R28_knob_sweep", "grid_sha256": grid_sha256},
        )

        return {
            "origin": "R28",
            "grid_sha256": grid_sha256,
            "candidate_count": len(candidates),
            "new_candidate_decisions": sum(1 for r in candidate_results if r.is_new_decision),
            "redisplayed_candidate_scores": sum(1 for r in candidate_results if not r.is_new_decision),
            "new_ranking_decision": ranking_res.is_new_decision,
            "ranking_redisplay": not ranking_res.is_new_decision,
            "current_distinct_decisions": self.distinct_decisions_count,
        }

    def register_edit_sweep(self, sweep_result: Mapping[str, Any]) -> dict[str, Any]:
        """Ingest R30 weight-edit sweep results and register candidate scores and selection gate."""
        if not isinstance(sweep_result, Mapping):
            raise TypeError("sweep_result must be a mapping")
        split = sweep_result.get("split", SELECTION_SPLIT)
        _reject_protected(split)
        if split != SELECTION_SPLIT:
            raise ValueError(f"R56 registers selection sweeps, got split {split!r}")

        protocol = sweep_result.get("protocol_sha256", "")
        suite = sweep_result.get("suite_sha256", "")
        candidates = sweep_result.get("candidates", [])

        candidate_results: list[RecordResult] = []
        for cand in candidates:
            cand_id = cand["candidate_id"]
            state_sha = cand.get("state_sha256", "")
            gate = cand.get("selection_gate", {})
            res = self.ledger.record_decision(
                EVENT_CANDIDATE_SCORE,
                {
                    "candidate_id": cand_id,
                    "state_sha256": state_sha,
                    "protocol_sha256": protocol,
                    "suite_sha256": suite,
                    "selection_gate": gate,
                },
                metadata={"origin": "R30_edit_sweep", "candidate_id": cand_id},
            )
            candidate_results.append(res)

        selected_ids = sweep_result.get("selected_candidate_ids", [])
        ranking_res = self.ledger.record_decision(
            EVENT_RANKING_DECISION,
            {
                "protocol_sha256": protocol,
                "suite_sha256": suite,
                "selected_candidate_ids": sorted(selected_ids),
                "evaluated_candidate_ids": [c["candidate_id"] for c in candidates],
            },
            metadata={"origin": "R30_edit_sweep"},
        )

        return {
            "origin": "R30",
            "candidate_count": len(candidates),
            "new_candidate_decisions": sum(1 for r in candidate_results if r.is_new_decision),
            "redisplayed_candidate_scores": sum(1 for r in candidate_results if not r.is_new_decision),
            "new_ranking_decision": ranking_res.is_new_decision,
            "ranking_redisplay": not ranking_res.is_new_decision,
            "current_distinct_decisions": self.distinct_decisions_count,
        }

    def register_paired_gate(
        self,
        gate_result: Any,
        *,
        candidate_a: str,
        candidate_b: str,
        protocol_version: str = "selection-paired-gate-v1",
    ) -> RecordResult:
        """Ingest R46 paired selection gate comparison between candidate_a and candidate_b."""
        if hasattr(gate_result, "status"):
            status = gate_result.status
            wins_b = getattr(gate_result, "wins_b", 0)
            losses_c = getattr(gate_result, "losses_c", 0)
            p_val = getattr(gate_result, "one_sided_p_value", None)
            net_gain = getattr(gate_result, "net_gain_rows", None)
            prot = getattr(gate_result, "protocol_version", protocol_version)
        elif isinstance(gate_result, Mapping):
            status = gate_result.get("status", "")
            wins_b = gate_result.get("wins_b", 0)
            losses_c = gate_result.get("losses_c", 0)
            p_val = gate_result.get("one_sided_p_value")
            net_gain = gate_result.get("net_gain_rows")
            prot = gate_result.get("protocol_version", protocol_version)
        else:
            raise TypeError("gate_result must be a PairedSelectionResult or mapping")

        payload = {
            "candidate_a": str(candidate_a),
            "candidate_b": str(candidate_b),
            "protocol_version": str(prot),
            "status": str(status),
            "wins_b": int(wins_b),
            "losses_c": int(losses_c),
            "one_sided_p_value": float(p_val) if p_val is not None else None,
            "net_gain_rows": int(net_gain) if net_gain is not None else None,
        }
        return self.ledger.record_decision(
            EVENT_THRESHOLD_SEARCH,
            payload,
            metadata={"origin": "R46_paired_gate", "candidate_a": candidate_a, "candidate_b": candidate_b},
        )

    def register_dream_trials(self, trial_report: Any) -> dict[str, Any]:
        """Ingest R87 dream trials report and register trial candidate scores and ranking."""
        records = getattr(trial_report, "records", None)
        ranking = getattr(trial_report, "ranking", None)
        selected = getattr(trial_report, "selected_batch_ids", None)
        incumbent_fp = getattr(trial_report, "incumbent_fingerprint", "")

        if records is None and isinstance(trial_report, Mapping):
            records = trial_report.get("records", [])
            ranking = trial_report.get("ranking", [])
            selected = trial_report.get("selected_batch_ids", [])
            incumbent_fp = trial_report.get("incumbent_fingerprint", "")

        if records is None:
            raise TypeError("trial_report must be a TrialReport or mapping with 'records'")

        candidate_results: list[RecordResult] = []
        for rec in records:
            b_id = getattr(rec, "batch_id", None) or rec.get("batch_id")
            st = getattr(rec, "status", None) or rec.get("status")
            imp = getattr(rec, "improvement", None) if hasattr(rec, "improvement") else rec.get("improvement")
            res = self.ledger.record_decision(
                EVENT_CANDIDATE_SCORE,
                {
                    "batch_id": b_id,
                    "status": st,
                    "improvement": float(imp) if imp is not None else None,
                    "incumbent_fingerprint": incumbent_fp,
                },
                metadata={"origin": "R87_dream_trial", "batch_id": b_id},
            )
            candidate_results.append(res)

        ranking_res = self.ledger.record_decision(
            EVENT_RANKING_DECISION,
            {
                "ranking": list(ranking or []),
                "selected_batch_ids": list(selected or []),
                "incumbent_fingerprint": incumbent_fp,
            },
            metadata={"origin": "R87_dream_trial"},
        )

        return {
            "origin": "R87",
            "batch_count": len(records),
            "new_batch_decisions": sum(1 for r in candidate_results if r.is_new_decision),
            "redisplayed_batch_scores": sum(1 for r in candidate_results if not r.is_new_decision),
            "new_ranking_decision": ranking_res.is_new_decision,
            "ranking_redisplay": not ranking_res.is_new_decision,
            "current_distinct_decisions": self.distinct_decisions_count,
        }

    def join_with_eval_lockout(self, eval_ledger_path: str | Path) -> dict[str, Any]:
        """Cross-check selection decisions with R47 eval lockout ledger events."""
        path = Path(eval_ledger_path)
        if path.is_dir():
            events_file = path / "events.jsonl"
        else:
            events_file = path

        if not events_file.exists():
            return {
                "measurement_label": RESULT_LABEL,
                "eval_ledger_found": False,
                "selection_distinct_decisions": self.distinct_decisions_count,
                "candidates_in_final_eval": [],
                "high_reuse_warning": False,
            }

        final_eval_candidates: list[dict[str, Any]] = []
        with events_file.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if line:
                    ev = json.loads(line)
                    final_eval_candidates.append({
                        "event": ev.get("event"),
                        "candidate_key": ev.get("candidate_key"),
                        "checkpoint_sha256": ev.get("checkpoint_sha256"),
                        "protocol_sha256": ev.get("protocol_sha256"),
                        "timestamp": ev.get("timestamp"),
                    })

        # High reuse heuristic: more than 20 selection decisions before final eval
        high_reuse = self.distinct_decisions_count >= 20

        return {
            "measurement_label": RESULT_LABEL,
            "eval_ledger_found": True,
            "selection_distinct_decisions": self.distinct_decisions_count,
            "final_eval_events_count": len(final_eval_candidates),
            "candidates_in_final_eval": final_eval_candidates,
            "high_reuse_warning": high_reuse,
            "warning": (
                "Candidate entered final evaluation after extensive selection split tuning. "
                "Nominal selection p-values are uncalibrated."
                if high_reuse
                else None
            ),
        }

    def risk_report(self, alpha: float = 0.05) -> SelectionRiskReport:
        return self.ledger.risk_report(alpha=alpha)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m tools.ffn_observatory.research.selection_reuse",
        description="R56 selection reuse counter CLI [host]",
    )
    parser.add_argument("--ledger", required=True, help="Path to selection reuse ledger file (jsonl)")
    parser.add_argument("--status", action="store_true", help="Display summary counts of decisions and redisplays")
    parser.add_argument("--risk", action="store_true", help="Compute illustrative FWER and Bonferroni union bounds")
    parser.add_argument("--alpha", type=float, default=0.05, help="Single-test significance level (default 0.05)")
    parser.add_argument("--record-summary", help="Record a human-visible selection summary view with given ID")
    parser.add_argument("--ingest-knob-sweep", help="Path to R28 knob sweep JSON result file to ingest")
    parser.add_argument("--ingest-edit-sweep", help="Path to R30 edit sweep JSON result file to ingest")
    parser.add_argument("--join-eval-ledger", help="Path to R47 eval lockout ledger directory or events.jsonl")
    parser.add_argument("--json", action="store_true", help="Output machine-readable JSON")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    counter = SelectionReuseCounter(args.ledger)

    if args.ingest_knob_sweep:
        with open(args.ingest_knob_sweep, encoding="utf-8") as f:
            data = json.load(f)
        ingest_res = counter.register_knob_sweep(data)
        if args.json:
            print(json.dumps(ingest_res, indent=2))
        else:
            print(f"{RESULT_LABEL} Ingested R28 knob sweep:")
            print(f"  Candidates: {ingest_res['candidate_count']}")
            print(f"  New decisions: {ingest_res['new_candidate_decisions']}")
            print(f"  Redisplays: {ingest_res['redisplayed_candidate_scores']}")
            print(f"  Total distinct decisions: {ingest_res['current_distinct_decisions']}")

    if args.ingest_edit_sweep:
        with open(args.ingest_edit_sweep, encoding="utf-8") as f:
            data = json.load(f)
        ingest_res = counter.register_edit_sweep(data)
        if args.json:
            print(json.dumps(ingest_res, indent=2))
        else:
            print(f"{RESULT_LABEL} Ingested R30 edit sweep:")
            print(f"  Candidates: {ingest_res['candidate_count']}")
            print(f"  New decisions: {ingest_res['new_candidate_decisions']}")
            print(f"  Total distinct decisions: {ingest_res['current_distinct_decisions']}")

    if args.record_summary:
        rec = counter.record_selection_summary(
            summary_id=args.record_summary,
            displayed_candidate_ids=[],
            view_name="cli_summary_view",
        )
        if args.json:
            print(json.dumps(asdict(rec), indent=2))
        else:
            status = "NEW DECISION" if rec.is_new_decision else "CACHED REDISPLAY"
            print(f"{RESULT_LABEL} Summary recorded [{status}]: {args.record_summary}")
            print(f"  Distinct decisions: {rec.distinct_decisions_count}, Redisplays: {rec.redisplay_count}")

    if args.join_eval_ledger:
        join_res = counter.join_with_eval_lockout(args.join_eval_ledger)
        if args.json:
            print(json.dumps(join_res, indent=2))
        else:
            print(f"{RESULT_LABEL} Join with R47 eval lockout ledger:")
            print(f"  Selection decisions count: {join_res['selection_distinct_decisions']}")
            print(f"  Final eval events count: {join_res['final_eval_events_count']}")
            if join_res["high_reuse_warning"]:
                print(f"  WARNING: {join_res['warning']}")

    if args.risk:
        report = counter.risk_report(alpha=args.alpha)
        if args.json:
            print(json.dumps(report.to_dict(), indent=2))
        else:
            print(f"{RESULT_LABEL} Selection Reuse Risk Report (split={report.split}, rows={report.selection_row_count}):")
            print(f"  Total events: {report.total_events} (distinct decisions: {report.distinct_decisions_count}, redisplays: {report.redisplay_count})")
            print(f"  Alpha: {report.alpha}")
            print(f"  Illustrative FWER (independent): {report.illustrative_fwer_independent:.4f}")
            print(f"  Bonferroni union bound:          {report.bonferroni_union_bound:.4f}")
            print(f"  Assumptions:\n    - Independent: {report.assumptions['fwer_independent']}\n    - Union bound: {report.assumptions['bonferroni_union_bound']}")
            print(f"  Adaptive search warning: {report.adaptive_warning}")
    elif args.status or (not args.ingest_knob_sweep and not args.ingest_edit_sweep and not args.record_summary and not args.join_eval_ledger):
        summ = counter.ledger.summary()
        if args.json:
            print(json.dumps(summ, indent=2))
        else:
            print(f"{RESULT_LABEL} Selection Reuse Counter:")
            print(f"  Distinct decisions: {summ['distinct_decisions_count']}")
            print(f"  Cached redisplays:  {summ['redisplay_count']}")
            print(f"  Total events:       {summ['total_events']}")
            print("  Decisions by type:")
            for k, v in summ["decisions_by_type"].items():
                print(f"    {k}: {v}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
