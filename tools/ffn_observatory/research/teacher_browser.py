"""Teacher failure and confidence browser (F125 / R125) [host].

Reads saved teacher records and shows misses and low-margin targets. The low-margin rule is margin < threshold, with
the threshold and the margin definition declared by the caller. Final-eval records are never training targets: the
training filter raises if one is present, and the page shows them only as inspection rows under an explicit
authorization flag.

Record fields: row_id, split, checkpoint, gold, produced, correct (bool), margin (float).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

FINAL_EVAL_SPLIT = "final_eval"


class ProtectedSplitError(PermissionError):
    """A request would use final-eval records as training targets."""


class ReconciliationError(ValueError):
    """Raised when saved teacher records do not reconcile with the selected run."""


@dataclass(frozen=True)
class TeacherBrowserConfig:
    low_margin_threshold: float
    margin_definition: str

    def __post_init__(self) -> None:
        if self.low_margin_threshold is None or not math.isfinite(self.low_margin_threshold):
            raise ValueError(f"low_margin_threshold must be a finite number, got {self.low_margin_threshold!r}")
        if not self.margin_definition or not self.margin_definition.strip():
            raise ValueError("margin_definition must be declared by the caller")


def _is_low_margin(record: Mapping, config: TeacherBrowserConfig) -> bool:
    margin = float(record["margin"])
    if not math.isfinite(margin):
        raise ValueError(f"record {record.get('row_id', '<unknown>')!r} has a non-finite margin")
    evidence = record.get("evaluator_evidence")
    if not isinstance(evidence, Mapping) or not isinstance(evidence.get("correct"), bool):
        raise TypeError(f"record {record.get('row_id', '<unknown>')!r} needs evaluator_evidence with a correct boolean")
    if evidence["correct"] != record.get("correct"):
        raise ValueError(f"record {record.get('row_id', '<unknown>')!r} correctness conflicts with evaluator evidence")
    if not isinstance(record.get("decode_mode"), str) or not record["decode_mode"].strip():
        raise ValueError(f"record {record.get('row_id', '<unknown>')!r} needs a decode_mode")
    return margin < config.low_margin_threshold


def summarize_teacher_records(records: Sequence[Mapping], *, config: TeacherBrowserConfig) -> dict:
    by_split: dict[str, dict[str, int]] = {}
    by_checkpoint: dict[str, dict[str, int]] = {}
    by_mode: dict[str, dict[str, int]] = {}
    for record in records:
        _is_low_margin(record, config)
        split_counts = by_split.setdefault(record["split"], {"rows": 0, "misses": 0, "low_margin": 0})
        checkpoint_counts = by_checkpoint.setdefault(record["checkpoint"], {"rows": 0, "misses": 0, "low_margin": 0})
        mode_counts = by_mode.setdefault(record["decode_mode"], {"rows": 0, "misses": 0, "low_margin": 0})
        split_counts["rows"] += 1
        is_miss = not record["correct"]
        is_low_margin = float(record["margin"]) < config.low_margin_threshold
        for counts in (checkpoint_counts, mode_counts):
            counts["rows"] += 1
            counts["misses"] += 1 if is_miss else 0
            counts["low_margin"] += 1 if is_low_margin else 0
        split_counts["misses"] += 1 if is_miss else 0
        split_counts["low_margin"] += 1 if is_low_margin else 0
    misses = sum(split["misses"] for split in by_split.values())
    return {
        "total": len(records),
        "correct": len(records) - misses,
        "misses": misses,
        "low_margin": sum(split["low_margin"] for split in by_split.values()),
        "low_margin_threshold": config.low_margin_threshold,
        "margin_definition": config.margin_definition,
        "by_checkpoint": by_checkpoint,
        "by_decode_mode": by_mode,
        "by_split": by_split,
    }


def select_training_targets(records: Sequence[Mapping], *, config: TeacherBrowserConfig) -> list[Mapping]:
    """Misses or low-margin records, in input order. Refuses any final-eval record outright."""
    protected = [record["row_id"] for record in records if record["split"] == FINAL_EVAL_SPLIT]
    if protected:
        raise ProtectedSplitError(f"final-eval records cannot become training targets: {protected[:5]}")
    return [record for record in records if (not record["correct"]) or _is_low_margin(record, config)]


def reconcile_with_selected_run(
    selected_run: Mapping,
    records: Sequence[Mapping],
    *,
    config: TeacherBrowserConfig,
    raise_on_mismatch: bool = False,
) -> dict:
    """Reconcile saved teacher records against aggregate totals in a selected run.

    Verifies total rows, misses, correct counts, checkpoint consistency, and optional split/mode breakdowns.
    """
    summary = summarize_teacher_records(records, config=config)
    discrepancies: list[str] = []

    # Checkpoint reconciliation
    expected_checkpoint = selected_run.get("checkpoint")
    if expected_checkpoint:
        for idx, rec in enumerate(records):
            actual_chk = rec.get("checkpoint")
            if actual_chk != expected_checkpoint:
                discrepancies.append(
                    f"checkpoint mismatch on record {rec.get('row_id', idx)!r}: expected {expected_checkpoint!r}, got {actual_chk!r}"
                )
                break

    # Total rows reconciliation
    for key in ("total_rows", "total", "record_count", "rows"):
        if key in selected_run:
            expected_total = int(selected_run[key])
            if summary["total"] != expected_total:
                discrepancies.append(f"total rows mismatch: run declared {expected_total}, records have {summary['total']}")
            break

    # Misses reconciliation
    for key in ("misses", "miss_count"):
        if key in selected_run:
            expected_misses = int(selected_run[key])
            if summary["misses"] != expected_misses:
                discrepancies.append(f"misses mismatch: run declared {expected_misses}, records have {summary['misses']}")
            break

    # Correct reconciliation
    for key in ("correct", "correct_count"):
        if key in selected_run:
            expected_correct = int(selected_run[key])
            if summary["correct"] != expected_correct:
                discrepancies.append(f"correct mismatch: run declared {expected_correct}, records have {summary['correct']}")
            break

    # Low margin reconciliation
    for key in ("low_margin", "low_margin_count"):
        if key in selected_run:
            expected_lm = int(selected_run[key])
            if summary["low_margin"] != expected_lm:
                discrepancies.append(f"low_margin mismatch: run declared {expected_lm}, records have {summary['low_margin']}")
            break

    # Split breakdown reconciliation
    split_expectations = selected_run.get("by_split") or selected_run.get("splits")
    if isinstance(split_expectations, Mapping):
        for split_name, expected in split_expectations.items():
            actual_split = summary["by_split"].get(split_name, {"rows": 0, "misses": 0, "low_margin": 0})
            if isinstance(expected, int):
                if actual_split["rows"] != expected:
                    discrepancies.append(
                        f"split {split_name!r} row count mismatch: run declared {expected}, records have {actual_split['rows']}"
                    )
            elif isinstance(expected, Mapping):
                if "rows" in expected and actual_split["rows"] != expected["rows"]:
                    discrepancies.append(
                        f"split {split_name!r} row count mismatch: run declared {expected['rows']}, records have {actual_split['rows']}"
                    )
                if "misses" in expected and actual_split["misses"] != expected["misses"]:
                    discrepancies.append(
                        f"split {split_name!r} misses mismatch: run declared {expected['misses']}, records have {actual_split['misses']}"
                    )

    # Decode mode breakdown reconciliation
    mode_expectations = selected_run.get("by_decode_mode") or selected_run.get("decode_modes")
    if isinstance(mode_expectations, Mapping):
        for mode_name, expected in mode_expectations.items():
            actual_mode = summary["by_decode_mode"].get(mode_name, {"rows": 0, "misses": 0, "low_margin": 0})
            if isinstance(expected, int):
                if actual_mode["rows"] != expected:
                    discrepancies.append(
                        f"decode_mode {mode_name!r} row count mismatch: run declared {expected}, records have {actual_mode['rows']}"
                    )
            elif isinstance(expected, Mapping):
                if "rows" in expected and actual_mode["rows"] != expected["rows"]:
                    discrepancies.append(
                        f"decode_mode {mode_name!r} row count mismatch: run declared {expected['rows']}, records have {actual_mode['rows']}"
                    )
                if "misses" in expected and actual_mode["misses"] != expected["misses"]:
                    discrepancies.append(
                        f"decode_mode {mode_name!r} misses mismatch: run declared {expected['misses']}, records have {actual_mode['misses']}"
                    )

    reconciled = len(discrepancies) == 0
    if raise_on_mismatch and not reconciled:
        raise ReconciliationError(f"Teacher records do not reconcile with selected run: {'; '.join(discrepancies)}")

    return {
        "reconciled": reconciled,
        "run_id": selected_run.get("run_id"),
        "checkpoint": expected_checkpoint,
        "summary": summary,
        "discrepancies": discrepancies,
    }


def browse_teacher_records(
    records: Sequence[Mapping],
    *,
    config: TeacherBrowserConfig,
    page: int,
    page_size: int,
    authorized_final_eval_inspection: bool = False,
    selected_run: Mapping | None = None,
) -> dict:
    if page < 1 or page_size < 1:
        raise ValueError(f"page and page_size must be at least 1, got {page}, {page_size}")
    visible: list[dict] = []
    hidden_protected_rows = 0
    for record in records:
        is_protected = record["split"] == FINAL_EVAL_SPLIT
        if is_protected and not authorized_final_eval_inspection:
            hidden_protected_rows += 1
            continue
        visible.append({
            "row_id": record["row_id"],
            "split": record["split"],
            "checkpoint": record["checkpoint"],
            "decode_mode": record["decode_mode"],
            "gold": record["gold"],
            "produced": record["produced"],
            "correct": bool(record["correct"]),
            "margin": float(record["margin"]),
            "evaluator_evidence": dict(record["evaluator_evidence"]),
            "low_margin": _is_low_margin(record, config),
            "inspection_only": is_protected,
        })
    start = (page - 1) * page_size
    result = {
        "rows": visible[start:start + page_size],
        "total_rows": len(visible),
        "hidden_protected_rows": hidden_protected_rows,
        "margin_definition": config.margin_definition,
        "low_margin_threshold": config.low_margin_threshold,
    }
    if selected_run is not None:
        result["reconciliation"] = reconcile_with_selected_run(selected_run, records, config=config)
    return result
