"""Probe monitor (plan rule 3, monitors): scores the frozen F51 probe and runs the overfit trip rule [host].

The probe is read only through the F52 guard, as principal "monitor". Selection search cannot read it.
"""

from __future__ import annotations

from pathlib import Path

from tools.ffn_observatory.research.split_access import read_split_rows
from tools.ffn_observatory.research.split_registry import probe_registry

OVERFIT_PROBE_DROP_POINTS = 2.0
MONITOR_PRINCIPAL = "monitor"


def read_frozen_probe_for_monitor(frozen_directory: Path, *, purpose: str, log_path: Path,
                                  candidate_id: str, split_hash: str) -> list[dict]:
    return read_split_rows("probe", principal=MONITOR_PRINCIPAL, purpose=purpose,
                           registry=probe_registry(frozen_directory), log_path=Path(log_path),
                           candidate_id=candidate_id, split_hash=split_hash, output_scope="restricted_monitor_rows")


def _bucket(rows: list[dict]) -> dict:
    total = len(rows)
    correct = sum(1 for row in rows if row["correct"])
    return {"rows": total, "correct": correct, "accuracy": None if total == 0 else correct / total}


def aggregate_probe(rows: list[dict]) -> dict:
    classes = sorted({row["class"] for row in rows})
    return {
        "overall": _bucket(rows),
        "by_class": {name: _bucket([r for r in rows if r["class"] == name]) for name in classes},
        "by_digit_length": {d: _bucket([r for r in rows if r["digit_length"] == d]) for d in range(1, 7)},
    }


def overfit_trip(*, selection_delta_points: float | None, probe_delta_points: float | None) -> dict:
    """Trips when selection rises while the probe falls by OVERFIT_PROBE_DROP_POINTS or more. Missing input is unknown."""
    if selection_delta_points is None or probe_delta_points is None:
        return {"tripped": None, "reason": "missing selection or probe delta: unknown, not healthy"}
    tripped = selection_delta_points > 0 and probe_delta_points <= -OVERFIT_PROBE_DROP_POINTS
    return {"tripped": tripped, "selection_delta_points": selection_delta_points,
            "probe_delta_points": probe_delta_points, "threshold_points": OVERFIT_PROBE_DROP_POINTS}


def read_frozen_probe_for_overfit_monitor(frozen_directory: Path, *, purpose: str, log_path: Path,
                                          candidate_id: str = "monitor_candidate",
                                          split_hash: str | None = None) -> list[dict]:
    """F54 probe read path, fixed to the F52 monitor principal."""
    reg = probe_registry(Path(frozen_directory))
    expected_hash = split_hash or (reg.get("probe", {}).get("sha256") if reg else None)
    return read_split_rows("probe", principal=MONITOR_PRINCIPAL, purpose=purpose,
                           registry=reg, log_path=Path(log_path),
                           candidate_id=candidate_id, split_hash=expected_hash)
