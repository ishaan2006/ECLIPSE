"""F53 / R53 wild-probe audit report (E047) [host].

Compares a candidate with the reference (the explicit v2 student) on identical probe rows, per class and per digit length.
A bucket is flagged when its accuracy is at least OVERFIT_PROBE_DROP_POINTS (2.0) percentage points below the reference.
The comparison uses exact fractions, so a difference of exactly -2.0 points is flagged and -1.99 is not, with no float error.

Empty buckets on either side are unknown (status "unknown", flagged None), never zero. This module does no I/O: the caller
supplies rows that were already read through the split-access guard by an authorized audit principal. Row text is not
part of the output; only counts, denominators and flags are.
"""

from __future__ import annotations

from fractions import Fraction
from pathlib import Path
from typing import Any

from tools.ffn_observatory.research.monitor_probe import OVERFIT_PROBE_DROP_POINTS, aggregate_probe
from tools.ffn_observatory.research.split_access import SplitAccessDenied, read_split_rows
from tools.ffn_observatory.research.split_registry import probe_registry
from tools.ffn_observatory.research.statistics import (
    PairedRow,
    paired_bucket_bootstrap_intervals,
)

SMALL_BUCKET_ROWS = 20
DEFAULT_REFERENCE_LABEL = "v2 student"
AUTHORIZED_AUDIT_ROLES = frozenset({"audit", "e047_audit"})


def _validated_paired_rows(candidate_rows: list[dict], reference_rows: list[dict]) -> None:
    candidate_ids = [row["row_id"] for row in candidate_rows]
    reference_ids = [row["row_id"] for row in reference_rows]
    if len(set(candidate_ids)) != len(candidate_ids) or len(set(reference_ids)) != len(reference_ids):
        raise ValueError("probe row_id values must be unique within each side")
    if set(candidate_ids) != set(reference_ids):
        raise ValueError("candidate and reference must score identical probe rows; the row_id sets differ")
    reference_by_id = {row["row_id"]: row for row in reference_rows}
    for row in candidate_rows:
        other = reference_by_id[row["row_id"]]
        if (row["class"], row["digit_length"]) != (other["class"], other["digit_length"]):
            raise ValueError(f"row {row['row_id']!r} has different class or digit length on the two sides")


def _compare_bucket(
    candidate: dict,
    reference: dict,
    threshold_points: float,
    paired_interval: list[float] | None = None,
) -> dict[str, Any]:
    candidate_rows, reference_rows = candidate["rows"], reference["rows"]
    entry: dict[str, Any] = {
        "candidate_correct": candidate["correct"],
        "candidate_rows": candidate_rows,
        "reference_correct": reference["correct"],
        "reference_rows": reference_rows,
    }
    if candidate_rows == 0 or reference_rows == 0:
        entry.update({
            "status": "unknown",
            "flagged": None,
            "difference_points": None,
            "difference_points_float": None,
            "small_bucket_uncertainty": None,
            "paired_interval": None,
            "paired_change_pp_interval": None,
        })
        return entry
    difference = 100 * (Fraction(candidate["correct"], candidate_rows) - Fraction(reference["correct"], reference_rows))
    entry.update({
        "status": "compared",
        "flagged": difference <= -Fraction(threshold_points),
        "difference_points": difference,
        "difference_points_float": float(difference),
        "small_bucket_uncertainty": min(candidate_rows, reference_rows) < SMALL_BUCKET_ROWS,
        "paired_interval": paired_interval,
        "paired_change_pp_interval": paired_interval,
    })
    return entry


def audit_candidate_against_reference(
    candidate_rows: list[dict],
    reference_rows: list[dict],
    *,
    reference_label: str = DEFAULT_REFERENCE_LABEL,
    threshold_points: float = OVERFIT_PROBE_DROP_POINTS,
    role: str = "audit",
    output_role: str | None = None,
    bootstrap_resamples: int = 1000,
    bootstrap_seed: int = 0,
    confidence_percent: float = 95.0,
) -> dict[str, Any]:
    effective_role = output_role if output_role is not None else role
    if effective_role not in AUTHORIZED_AUDIT_ROLES:
        raise PermissionError(
            f"role {effective_role!r} is not authorized: detailed protected results are visible only to the authorized audit role"
        )
    _validated_paired_rows(candidate_rows, reference_rows)
    reference_by_id = {row["row_id"]: row for row in reference_rows}
    candidate_buckets = aggregate_probe(candidate_rows)
    reference_buckets = aggregate_probe(reference_rows)

    class_stats = None
    dl_stats = None
    if len(candidate_rows) > 0 and bootstrap_resamples > 0:
        paired_class_rows = [
            PairedRow(
                row_id=str(row["row_id"]),
                bucket=str(row["class"]),
                cluster_id=None,
                incumbent=bool(reference_by_id[row["row_id"]]["correct"]),
                candidate=bool(row["correct"]),
            )
            for row in candidate_rows
        ]
        paired_dl_rows = [
            PairedRow(
                row_id=str(row["row_id"]),
                bucket=str(row["digit_length"]),
                cluster_id=None,
                incumbent=bool(reference_by_id[row["row_id"]]["correct"]),
                candidate=bool(row["correct"]),
            )
            for row in candidate_rows
        ]
        class_stats = paired_bucket_bootstrap_intervals(
            paired_class_rows,
            resamples=bootstrap_resamples,
            seed=bootstrap_seed,
            confidence_percent=confidence_percent,
            minimum_units_per_bucket=1,
        )
        dl_stats = paired_bucket_bootstrap_intervals(
            paired_dl_rows,
            resamples=bootstrap_resamples,
            seed=bootstrap_seed,
            confidence_percent=confidence_percent,
            minimum_units_per_bucket=1,
        )

    empty = {"rows": 0, "correct": 0}
    class_keys = sorted(set(candidate_buckets["by_class"]) | set(reference_buckets["by_class"]), key=str)
    by_class = {}
    for key in class_keys:
        cand_b = candidate_buckets["by_class"].get(key, empty)
        ref_b = reference_buckets["by_class"].get(key, empty)
        interval = None
        if class_stats and str(key) in class_stats.get("buckets", {}):
            interval = class_stats["buckets"][str(key)].get("paired_change_pp_interval")
        by_class[key] = _compare_bucket(cand_b, ref_b, threshold_points, paired_interval=interval)

    dl_keys = sorted(
        set(candidate_buckets["by_digit_length"]) | set(reference_buckets["by_digit_length"]),
        key=lambda x: int(x),
    )
    by_digit_length = {}
    for key in dl_keys:
        cand_b = candidate_buckets["by_digit_length"].get(key, empty)
        ref_b = reference_buckets["by_digit_length"].get(key, empty)
        interval = None
        if dl_stats and str(key) in dl_stats.get("buckets", {}):
            interval = dl_stats["buckets"][str(key)].get("paired_change_pp_interval")
        by_digit_length[key] = _compare_bucket(cand_b, ref_b, threshold_points, paired_interval=interval)

    flagged_buckets = [f"class:{key}" for key, entry in by_class.items() if entry["flagged"]]
    flagged_buckets += [f"digit_length:{key}" for key, entry in by_digit_length.items() if entry["flagged"]]

    overall_interval = class_stats["overall"].get("paired_change_pp_interval") if class_stats else None

    return {
        "reference_label": reference_label,
        "threshold_points": threshold_points,
        "paired_rows": len(candidate_rows),
        "by_class": by_class,
        "by_digit_length": by_digit_length,
        "flagged_buckets": flagged_buckets,
        "overall_paired_interval": overall_interval,
        "overall_paired_change_pp_interval": overall_interval,
        "bootstrap_resamples": bootstrap_resamples,
        "bootstrap_seed": bootstrap_seed,
        "confidence_percent": confidence_percent,
        "interval_method": "paired-percentile-bootstrap",
        "output_role": effective_role,
        "measurement_label": "[host]",
    }


def audit_frozen_probe(
    candidate_rows: list[dict],
    *,
    frozen_directory: Path,
    log_path: Path,
    reference_label: str = DEFAULT_REFERENCE_LABEL,
    candidate_id: str = "e047_candidate",
    split_hash: str | None = None,
    principal: str = "e047_audit",
    role: str = "audit",
    output_role: str | None = None,
    bootstrap_resamples: int = 1000,
    bootstrap_seed: int = 0,
    confidence_percent: float = 95.0,
) -> dict[str, Any]:
    """Read the reference probe via F52's audit-only principal and compare paired candidate results."""
    effective_role = output_role if output_role is not None else role
    if effective_role not in AUTHORIZED_AUDIT_ROLES:
        raise PermissionError(
            f"output role {effective_role!r} is not authorized: detailed protected results are visible only to the authorized audit role"
        )
    if principal not in AUTHORIZED_AUDIT_ROLES:
        raise SplitAccessDenied(
            f"principal {principal!r} is not authorized for wild-probe audit; authorized audit role only"
        )
    reg = probe_registry(Path(frozen_directory))
    expected_hash = split_hash or (reg.get("probe", {}).get("sha256") if reg else None)
    reference_rows = read_split_rows(
        "probe",
        principal=principal,
        purpose="F53 final-candidate audit",
        registry=reg,
        log_path=Path(log_path),
        candidate_id=candidate_id,
        split_hash=expected_hash,
        output_scope="audit_report",
    )
    report = audit_candidate_against_reference(
        candidate_rows,
        reference_rows,
        reference_label=reference_label,
        threshold_points=OVERFIT_PROBE_DROP_POINTS,
        role=effective_role,
        bootstrap_resamples=bootstrap_resamples,
        bootstrap_seed=bootstrap_seed,
        confidence_percent=confidence_percent,
    )
    report["probe_access"] = {"guard": "F52", "principal": principal, "output_role": effective_role}
    return report
