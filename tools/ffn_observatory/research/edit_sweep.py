"""R30 isolated, hash-addressed weight-edit selection sweeps. [host]

Callers provide row-aligned outcome maps or an evaluator over isolated candidate
states. This module does not open evaluation datasets. Final evaluation is only
an explicit caller action and is guarded by a durable per-candidate ledger.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import torch

from tools.ffn_observatory.research.gates import (
    GATE_FAIL,
    GATE_PASS,
    GATE_PENDING,
    evaluate_final_no_regression,
    evaluate_paired_selection_gate,
)
from tools.ffn_observatory.research.weight_edit_preview import preview_weight_edits

FINAL_EVAL_SPLITS = frozenset({"final_eval", "final-eval", "protected", "frozen_probe", "probe"})


def _canonical_bytes(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def _tensor_bytes(tensor: torch.Tensor) -> bytes:
    contiguous = tensor.detach().cpu().contiguous()
    return contiguous.view(torch.uint8).numpy().tobytes()


def state_sha256(state: Mapping[str, torch.Tensor]) -> str:
    """Stable state identity including tensor names, dtypes, shapes, and raw bytes."""
    digest = hashlib.sha256()
    for name in sorted(state):
        value = state[name]
        if not isinstance(value, torch.Tensor):
            raise TypeError(f"state value {name!r} is not a tensor")
        digest.update(_canonical_bytes({"name": name, "dtype": str(value.dtype), "shape": list(value.shape)}))
        digest.update(_tensor_bytes(value))
    return digest.hexdigest()


def candidate_state(
    incumbent: Mapping[str, torch.Tensor], deltas: Mapping[str, torch.Tensor], shifts: Mapping[str, int]
) -> tuple[dict[str, torch.Tensor], str]:
    """Return an independent candidate state formed from R29 decoded deltas."""
    preview = preview_weight_edits(incumbent, deltas, shifts)
    candidate = {name: tensor.detach().clone() for name, tensor in incumbent.items()}
    for name, edit in preview.tensors.items():
        candidate[name] = (candidate[name].to(torch.float64) + edit.decoded_delta).to(candidate[name].dtype)
    return candidate, state_sha256(candidate)


class FinalEvalReuseError(PermissionError):
    """This exact candidate/protocol/suite has already reserved final evaluation."""


class FinalEvalLedger:
    """Append-only hash-chain ledger that consumes a final-eval execution once."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.lock_path = self.path.with_suffix(self.path.suffix + ".lock")

    def _events(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        events = [json.loads(line) for line in self.path.read_text(encoding="utf-8").splitlines() if line]
        previous = "0" * 64
        for event in events:
            stored = event.pop("event_sha256", None)
            if event.get("previous_event_sha256") != previous:
                raise ValueError("final-eval ledger chain is broken")
            expected = hashlib.sha256(_canonical_bytes(event)).hexdigest()
            if stored != expected:
                raise ValueError("final-eval ledger event hash mismatch")
            event["event_sha256"] = stored
            previous = stored
        return events

    def reserve(self, candidate_sha256: str, protocol_sha256: str, suite_sha256: str) -> str:
        for label, value in (("candidate", candidate_sha256), ("protocol", protocol_sha256), ("suite", suite_sha256)):
            if len(value) != 64 or any(character not in "0123456789abcdef" for character in value):
                raise ValueError(f"{label} hash must be lowercase SHA-256")
        key = hashlib.sha256(_canonical_bytes({"candidate": candidate_sha256, "protocol": protocol_sha256,
                                               "suite": suite_sha256})).hexdigest()
        with self.lock_path.open("a+") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            events = self._events()
            if any(event.get("candidate_key") == key for event in events):
                raise FinalEvalReuseError("final-eval access already reserved or consumed for this candidate/protocol/suite")
            event: dict[str, Any] = {
                "event": "final_eval_reserved", "candidate_key": key,
                "candidate_sha256": candidate_sha256, "protocol_sha256": protocol_sha256,
                "suite_sha256": suite_sha256,
                "previous_event_sha256": events[-1]["event_sha256"] if events else "0" * 64,
            }
            event["event_sha256"] = hashlib.sha256(_canonical_bytes(event)).hexdigest()
            with self.path.open("a", encoding="utf-8") as output:
                output.write(json.dumps(event, sort_keys=True) + "\n")
                output.flush()
                os.fsync(output.fileno())
            fcntl.flock(lock, fcntl.LOCK_UN)
        return key


def run_edit_sweep(
    incumbent: Mapping[str, torch.Tensor],
    edit_grid: Sequence[Mapping[str, Any]],
    frozen_shifts: Mapping[str, int],
    incumbent_outcomes: Mapping[str, bool | None],
    *,
    decode_mode: str,
    protocol_sha256: str,
    suite_sha256: str,
    split: str = "selection",
    final_eval_ledger: FinalEvalLedger | None = None,
    final_candidate_ids: Sequence[str] = (),
    final_metrics_by_hash: Mapping[str, Mapping[str, float | None]] | None = None,
    selection_evaluator: Callable[[Mapping[str, torch.Tensor]], Mapping[str, bool | None]] | None = None,
) -> dict[str, Any]:
    """Score precomputed paired outcome candidates and apply the R46 paired gate.

    ``final_candidate_ids`` authorizes one declared final-candidate stage only;
    final checks missing from ``final_metrics_by_hash`` stay pending. This method
    will not perform final-eval inference: it reserves the content identity before
    accepting caller-supplied metrics and refuses a repeated ledger reservation.
    """
    if split in FINAL_EVAL_SPLITS:
        raise PermissionError(f"edit sweeps cannot rank or search on protected split {split!r}")
    if split != "selection":
        raise ValueError("R30 edit sweep requires the declared selection split")
    if not edit_grid:
        raise ValueError("edit_grid must contain at least one candidate")
    if not decode_mode:
        raise ValueError("decode_mode must be nonempty")
    for label, value in (("protocol", protocol_sha256), ("suite", suite_sha256)):
        if len(value) != 64 or any(character not in "0123456789abcdef" for character in value):
            raise ValueError(f"{label} hash must be lowercase SHA-256")
    baseline_hash = state_sha256(incumbent)
    candidates: list[dict[str, Any]] = []
    original_hash = baseline_hash
    candidate_ids: set[str] = set()
    for index, specification in enumerate(edit_grid):
        if not isinstance(specification, Mapping):
            raise TypeError(f"candidate {index} must be a mapping")
        candidate_id = specification.get("candidate_id", str(index))
        if not isinstance(candidate_id, str) or not candidate_id or candidate_id in candidate_ids:
            raise ValueError("candidate_id values must be unique non-empty strings")
        candidate_ids.add(candidate_id)
        deltas = specification.get("deltas")
        outcomes = specification.get("outcomes")
        if not isinstance(deltas, Mapping) or (selection_evaluator is None and not isinstance(outcomes, Mapping)):
            raise TypeError(f"candidate {candidate_id!r} must include deltas and either outcomes or a selection evaluator")
        state, digest = candidate_state(incumbent, deltas, frozen_shifts)
        if selection_evaluator is not None:
            # Each call gets an independent state copy; evaluation cannot modify the incumbent
            # or leak mutations into the next candidate.
            outcomes = selection_evaluator({name: tensor.detach().clone() for name, tensor in state.items()})
        if not isinstance(outcomes, Mapping):
            raise TypeError(f"selection evaluator for {candidate_id!r} must return a row-outcome mapping")
        gate = evaluate_paired_selection_gate(
            incumbent_outcomes, outcomes,
            incumbent_mode=decode_mode, candidate_mode=decode_mode,
        )
        candidates.append({
            "candidate_id": candidate_id, "candidate_sha256": digest,
            "selection_status": gate.status,
            "selection": {"wins_b": gate.wins_b, "losses_c": gate.losses_c, "row_count": gate.row_count,
                          "net_gain_rows": gate.net_gain_rows, "one_sided_p_value": gate.one_sided_p_value,
                          "unscored_row_ids": list(gate.unscored_row_ids),
                          "protocol_version": gate.protocol_version, "reason": gate.reason},
            "status": gate.status,
            "final_checks": None,
            "candidate_state": state,
        })
        if state_sha256(incumbent) != original_hash:
            raise RuntimeError("incumbent state changed during isolated edit sweep")

    final_ids = set(final_candidate_ids)
    if final_ids and final_eval_ledger is None:
        raise ValueError("declared final candidates require a FinalEvalLedger")
    metrics = final_metrics_by_hash or {}
    for candidate in candidates:
        if candidate["candidate_id"] not in final_ids:
            continue
        if candidate["selection_status"] != GATE_PASS:
            candidate["status"] = candidate["selection_status"]
            continue
        final_eval_ledger.reserve(candidate["candidate_sha256"], protocol_sha256, suite_sha256)  # type: ignore[union-attr]
        checks = evaluate_final_no_regression(metrics.get(candidate["candidate_sha256"], {}))
        candidate["final_checks"] = checks
        if any(value == GATE_FAIL for value in checks.values()):
            candidate["status"] = GATE_FAIL
        elif any(value == GATE_PENDING for value in checks.values()):
            candidate["status"] = GATE_PENDING
        else:
            candidate["status"] = GATE_PASS

    ranked = sorted(candidates, key=lambda item: (item["selection_status"] != GATE_PASS,
                                                   item["candidate_sha256"]))
    accepted = next((row["candidate_sha256"] for row in ranked if row["status"] == GATE_PASS), None)
    for row in candidates:
        row.pop("candidate_state")
    return {
        "schema": "r30-edit-sweep-v1", "measurement_label": "[host]",
        "incumbent_sha256": baseline_hash, "candidate_count": len(candidates),
        "searched_grid_selection_p_not_confirmatory": True,
        "ranked_candidate_hashes": [row["candidate_sha256"] for row in ranked],
        "accepted_candidate_sha256": accepted, "candidates": candidates,
    }
