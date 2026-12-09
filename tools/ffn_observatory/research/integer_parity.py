"""R41 stage-level integer parity and R42 end-to-end QAT-versus-integer accuracy gap.

Nothing here runs a model. Inputs are JSONL side files written by a runner:

* line 1 is a ``run_header`` record: ``{"record_type": "run_header", "schema": "ffn_integer_parity_side_v1",
  "side": "qat" | "integer", "label": "[host]" | "[host-int]", "provenance": {...} | null}``;
* later lines are ``stage_capture`` records (R41) or ``outcome`` records (R42).

R41 contract
    A stage plan declares the ordered stages and, per stage, the expected equivalence: ``exact_integer``
    or ``float_tolerance`` (the tolerance needs a written justification). Each side emits one
    ``stage_capture`` per (row_id, token_index, stage_name), either ``captured`` (values, shape, unit,
    scale, rounding, mask, router decision, accumulator width, origin) or ``unavailable`` with a reason.
    A missing capture counts as unavailable (``not_emitted``). Null is never zero: a ``null`` value or a
    null ``values`` field on a captured stage is refused, and an unavailable stage never compares equal.
    The earliest divergence is the first mismatching cell in position order (order of first appearance
    in the QAT file) and then plan stage order. Final outputs are never an input to the stage report.

R42 contract
    ``accuracy_gap`` reports only when both sides carry a complete provenance block (runner kind,
    execution path, git commit and four SHA-256 digests: tokenizer, grammar, runtime injection,
    evaluator) and the digests agree between the QAT and integer sides. Otherwise it returns
    ``status: "blocked"`` with reasons and no counts, so a missing gap is never read as zero.
    The integer runner (built by task INTGAP) must write that provenance into its run header.

Labels: the QAT side is ``[host]``; the integer side is ``[host-int]``. Never ``[device]``.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path

LABELS = {"qat": "[host]", "integer": "[host-int]"}
SIDE_SCHEMA = "ffn_integer_parity_side_v1"
STAGE_PLAN_SCHEMA = "ffn_stage_plan_v1"
RUN_HEADER_RECORD = "run_header"
STAGE_RECORD = "stage_capture"
OUTCOME_RECORD = "outcome"
COMPARISON_EXACT = "exact_integer"
COMPARISON_TOLERANCE = "float_tolerance"
INTEGER_RUNNER_KIND = "end_to_end_integer_runner"
INTEGER_EXECUTION_PATH = "end_to_end_integer"
QAT_RUNNER_KIND = "end_to_end_qat_runner"
QAT_EXECUTION_PATH = "end_to_end_qat"
PAIRED_PROVENANCE_HASH_FIELDS = ("tokenizer_sha256", "grammar_sha256", "runtime_injection_sha256", "evaluator_sha256")
EXPECTED_SELECTION_ROWS = 133
E044_MIN_GAP_ROWS = 3
# Declared semantic (not profiler) differences named in FFN_OBSERVATORY.md R41. A stage plan may tag a
# stage with one of these ids; a mismatch there is reported as semantic_mismatch, never as a bug.
SEMANTIC_DIFFERENCE_REGISTRY = {
    "relu_squared_expert_signed_square": "relu_squared_expert signed-square difference named in R41",
    "quantize_before_top_k": "quantize-before-top-k router difference named in R41",
}
_METADATA_FIELDS = ("shape", "unit", "scale", "rounding", "accumulator_bits", "mask", "router_decision", "origin")
_HEX_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_HEX_COMMIT = re.compile(r"^[0-9a-f]{7,40}$")


# ---------------------------------------------------------------- shared validation helpers


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_real(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _require_nonempty_string(value: object, what: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{what} must be a non-empty string, got {value!r}")
    return value


# ---------------------------------------------------------------- side files


def read_side_file(path: Path, side: str) -> tuple[dict, list[dict]]:
    """Read one side JSONL file. Returns (header, records); the header is validated, records are not."""
    if side not in LABELS:
        raise ValueError(f"side must be 'qat' or 'integer', got {side!r}")
    lines = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    if not lines:
        raise ValueError(f"{side} side file is empty: {path}")
    header = lines[0]
    if header.get("record_type") != RUN_HEADER_RECORD:
        raise ValueError(f"{side} side file must start with a run_header record")
    if header.get("schema") != SIDE_SCHEMA:
        raise ValueError(f"unsupported side schema {header.get('schema')!r}")
    if header.get("side") != side:
        raise ValueError(f"file declares side {header.get('side')!r} but was read as {side!r}")
    if header.get("label") != LABELS[side]:
        raise ValueError(f"{side} side must carry label {LABELS[side]!r}, got {header.get('label')!r}")
    provenance = header.get("provenance")
    if provenance is not None and not isinstance(provenance, dict):
        raise ValueError("provenance must be an object or null")
    return header, lines[1:]


# ---------------------------------------------------------------- R41: stage plan and captures


def load_stage_plan(plan: dict) -> list[dict]:
    """Validate a stage plan. Stage order in the plan is the execution order used for localisation."""
    if not isinstance(plan, dict) or plan.get("schema") != STAGE_PLAN_SCHEMA:
        raise ValueError(f"stage plan must declare schema {STAGE_PLAN_SCHEMA!r}")
    stages = plan.get("stages")
    if not isinstance(stages, list) or not stages:
        raise ValueError("stage plan must list at least one stage")
    seen: set[str] = set()
    validated: list[dict] = []
    for position, stage in enumerate(stages):
        if not isinstance(stage, dict):
            raise TypeError(f"stage {position} must be an object")
        name = _require_nonempty_string(stage.get("stage_name"), f"stage {position} stage_name")
        if name in seen:
            raise ValueError(f"duplicate stage_name {name!r}")
        seen.add(name)
        op_name = _require_nonempty_string(stage.get("op_name"), f"stage {name!r} op_name")
        comparison = stage.get("comparison")
        tolerance = None
        justification = None
        if comparison == COMPARISON_TOLERANCE:
            tolerance = stage.get("absolute_tolerance")
            if not _is_real(tolerance) or tolerance < 0:
                raise ValueError(f"stage {name!r} absolute_tolerance must be a finite number >= 0, got {tolerance!r}")
            justification = _require_nonempty_string(
                stage.get("justification"), f"stage {name!r} tolerance justification"
            )
        elif comparison != COMPARISON_EXACT:
            raise ValueError(
                f"stage {name!r} comparison must be {COMPARISON_EXACT!r} or "
                f"{COMPARISON_TOLERANCE!r}, got {comparison!r}"
            )
        semantic_id = stage.get("semantic_difference_id")
        if semantic_id is not None and semantic_id not in SEMANTIC_DIFFERENCE_REGISTRY:
            raise ValueError(f"stage {name!r} names unregistered semantic difference {semantic_id!r}")
        validated.append(
            {
                "stage_name": name,
                "op_name": op_name,
                "comparison": comparison,
                "absolute_tolerance": tolerance,
                "justification": justification,
                "semantic_difference_id": semantic_id,
            }
        )
    return validated


def _validate_capture(raw: dict, side: str) -> dict:
    if not isinstance(raw, dict) or raw.get("record_type") != STAGE_RECORD:
        raise ValueError(f"{side} record is not a {STAGE_RECORD} record")
    row_id = _require_nonempty_string(raw.get("row_id"), f"{side} row_id")
    token_index = raw.get("token_index")
    if not _is_int(token_index) or token_index < 0:
        raise ValueError(f"{side} row {row_id!r}: token_index must be an integer >= 0, got {token_index!r}")
    stage_name = _require_nonempty_string(raw.get("stage_name"), f"{side} stage_name")
    base = {"row_id": row_id, "token_index": token_index, "stage_name": stage_name}
    status = raw.get("status")
    if status == "unavailable":
        if raw.get("values") is not None:
            raise ValueError(f"{side} {stage_name!r} is unavailable but carries values: null is not zero")
        reason = _require_nonempty_string(raw.get("unavailable_reason"), f"{side} {stage_name!r} unavailable_reason")
        return {**base, "status": "unavailable", "unavailable_reason": reason}
    if status != "captured":
        raise ValueError(f"{side} {stage_name!r}: status must be 'captured' or 'unavailable', got {status!r}")
    values = raw.get("values")
    if not isinstance(values, list) or not values:
        raise ValueError(f"{side} {stage_name!r} is captured with no values; use status unavailable")
    for index, value in enumerate(values):
        if value is None:
            raise ValueError(f"{side} {stage_name!r} element {index} is null: null is not zero")
        if not _is_real(value):
            raise ValueError(f"{side} {stage_name!r} element {index} is not a finite number: {value!r}")
    shape = raw.get("shape")
    if not isinstance(shape, list) or not shape or any(not _is_int(dim) or dim <= 0 for dim in shape):
        raise ValueError(f"{side} {stage_name!r}: shape must be a non-empty list of positive integers")
    if math.prod(shape) != len(values):
        raise ValueError(f"{side} {stage_name!r}: shape {shape} does not hold {len(values)} values")
    mask = raw.get("mask")
    if mask is not None and (not isinstance(mask, list) or len(mask) != len(values)):
        raise ValueError(f"{side} {stage_name!r}: mask must be null or a list with one entry per value")
    scale = raw.get("scale")
    if scale is not None and (not _is_real(scale) or scale <= 0):
        raise ValueError(f"{side} {stage_name!r}: scale must be null or a positive finite number")
    accumulator_bits = raw.get("accumulator_bits")
    if accumulator_bits is not None and (not _is_int(accumulator_bits) or accumulator_bits <= 0):
        raise ValueError(f"{side} {stage_name!r}: accumulator_bits must be null or a positive integer")
    return {
        **base,
        "status": "captured",
        "values": list(values),
        "shape": list(shape),
        "unit": _require_nonempty_string(raw.get("unit"), f"{side} {stage_name!r} unit"),
        "scale": scale,
        "rounding": raw.get("rounding"),
        "accumulator_bits": accumulator_bits,
        "mask": mask,
        "router_decision": raw.get("router_decision"),
        "origin": _require_nonempty_string(raw.get("origin"), f"{side} {stage_name!r} origin"),
    }


def _index_captures(records: list[dict], side: str, stage_names: set[str]) -> dict:
    indexed: dict = {}
    for raw in records:
        capture = _validate_capture(raw, side)
        if capture["stage_name"] not in stage_names:
            raise ValueError(f"{side} capture for undeclared stage {capture['stage_name']!r}")
        key = (capture["row_id"], capture["token_index"], capture["stage_name"])
        if key in indexed:
            raise ValueError(f"duplicate {side} capture for row {key[0]!r} token {key[1]} stage {key[2]!r}")
        indexed[key] = capture
    return indexed


def _compare_captured(stage: dict, qat: dict, integer: dict) -> tuple[str, str | None, int | None, object, object]:
    """Return (status, reason, first_differing_index, qat_value, integer_value) for two captured cells."""
    for field in _METADATA_FIELDS:
        if qat[field] != integer[field]:
            return "mismatch", f"metadata:{field}", None, None, None
    tolerance = stage["absolute_tolerance"]
    for index, (qat_value, integer_value) in enumerate(zip(qat["values"], integer["values"])):
        if stage["comparison"] == COMPARISON_EXACT:
            if not (_is_int(qat_value) and _is_int(integer_value)):
                raise ValueError(
                    f"exact_integer stage {stage['stage_name']!r} received non-integer values at element {index}"
                )
            equal = qat_value == integer_value
        else:
            equal = abs(qat_value - integer_value) <= tolerance
        if not equal:
            return "mismatch", "value", index, qat_value, integer_value
    return "match", None, None, None, None


def compare_stage_traces(stage_plan: dict, qat_records: list[dict], integer_records: list[dict]) -> dict:
    """Compare aligned stage captures and localise the earliest divergence. Never reads final outputs."""
    stages = load_stage_plan(stage_plan)
    stage_names = [stage["stage_name"] for stage in stages]
    qat = _index_captures(qat_records, "qat", set(stage_names))
    integer = _index_captures(integer_records, "integer", set(stage_names))
    positions = list(dict.fromkeys((row_id, token_index) for row_id, token_index, _name in qat))
    if not positions:
        raise ValueError("no QAT stage captures: nothing to compare")
    if set(positions) != {(row_id, token_index) for row_id, token_index, _name in integer}:
        raise ValueError("row/token positions differ between QAT and integer sides")
    cells: list[dict] = []
    for position_index, (row_id, token_index) in enumerate(positions):
        for stage_index, stage in enumerate(stages):
            key = (row_id, token_index, stage["stage_name"])
            cell = {
                "position_index": position_index,
                "stage_index": stage_index,
                "row_id": row_id,
                "token_index": token_index,
                "stage_name": stage["stage_name"],
                "op_name": stage["op_name"],
            }
            qat_cell, integer_cell = qat.get(key), integer.get(key)
            missing = []
            if qat_cell is None:
                missing.append("qat:not_emitted")
            elif qat_cell["status"] == "unavailable":
                missing.append(f"qat:{qat_cell['unavailable_reason']}")
            if integer_cell is None:
                missing.append("integer:not_emitted")
            elif integer_cell["status"] == "unavailable":
                missing.append(f"integer:{integer_cell['unavailable_reason']}")
            if missing:
                cells.append({**cell, "status": "unavailable", "reason": "; ".join(missing)})
                continue
            kind, reason, index, qat_value, integer_value = _compare_captured(stage, qat_cell, integer_cell)
            if kind == "match":
                cells.append({**cell, "status": "match", "reason": None})
                continue
            status = "semantic_mismatch" if stage["semantic_difference_id"] else "mismatch"
            cells.append(
                {
                    **cell,
                    "status": status,
                    "reason": reason,
                    "semantic_difference_id": stage["semantic_difference_id"],
                    "first_differing_element_index": index,
                    "qat_value": qat_value,
                    "integer_value": integer_value,
                }
            )
    return _summarise_cells(stage_names, positions, cells)


def _summarise_cells(stage_names: list[str], positions: list, cells: list[dict]) -> dict:
    # cells are already in (position order, stage order), so list index is the execution order.
    divergent_indexes = [
        index for index, cell in enumerate(cells) if cell["status"] in ("mismatch", "semantic_mismatch")
    ]
    earliest = None
    earlier_unavailable = None
    if divergent_indexes:
        first_index = divergent_indexes[0]
        first = cells[first_index]
        earliest = {
            key: first[key]
            for key in (
                "row_id",
                "token_index",
                "stage_name",
                "op_name",
                "status",
                "reason",
                "first_differing_element_index",
                "qat_value",
                "integer_value",
                "position_index",
                "stage_index",
            )
        }
        earlier_unavailable = sum(
            1 for cell in cells[:first_index] if cell["status"] == "unavailable" and cell["row_id"] == first["row_id"]
        )
    per_row: dict = {}
    for index in divergent_indexes:
        cell = cells[index]
        per_row.setdefault(
            cell["row_id"],
            {"stage_name": cell["stage_name"], "token_index": cell["token_index"], "status": cell["status"]},
        )
    divergent = [cells[index] for index in divergent_indexes]
    counts = {
        status: sum(1 for cell in cells if cell["status"] == status)
        for status in ("match", "mismatch", "semantic_mismatch", "unavailable")
    }
    if divergent:
        status = "diverged"
    elif counts["unavailable"]:
        status = "unavailable"
    else:
        status = "matched"
    return {
        "schema": "ffn_stage_parity_report_v1",
        "labels": LABELS,
        "stage_order": stage_names,
        "positions": len(positions),
        "cells_total": len(cells),
        "cell_counts": counts,
        "status": status,
        "global_parity_claim": status == "matched",
        "final_outputs_used": False,
        "earliest_divergence": earliest,
        "unavailable_cells_before_earliest_divergence_in_its_row": earlier_unavailable,
        "earliest_divergence_by_row": per_row,
        "cells": cells,
    }


# ---------------------------------------------------------------- final-output agreement (not parity)


def compare_outputs(qat_rows: list[dict], integer_rows: list[dict]) -> dict:
    """Final-output agreement only. It is never a parity claim; use compare_stage_traces for R41."""

    def indexed(rows: list[dict], label: str) -> dict:
        result = {}
        for row in rows:
            row_id = row["row_id"]
            if row_id in result:
                raise ValueError(f"duplicate {label} row_id: {row_id!r}")
            if "output" not in row:
                raise ValueError(f"missing output for {label} row {row_id!r}")
            result[row_id] = row
        return result

    qat, integer = indexed(qat_rows, "QAT"), indexed(integer_rows, "integer")
    if qat.keys() != integer.keys():
        raise ValueError("QAT and integer row_id sets differ")
    mismatches = [row_id for row_id in qat if qat[row_id]["output"] != integer[row_id]["output"]]
    return {
        "rows": len(qat),
        "mismatch_count": len(mismatches),
        "mismatch_row_ids": mismatches,
        "final_output_agreement": not mismatches,
        "global_parity_claim": False,
        "measurement_labels": {"qat": LABELS["qat"], "integer": LABELS["integer"]},
    }


# ---------------------------------------------------------------- R42: provenance and paired accuracy


def provenance_problems(provenance: dict | None, *, runner_kind: str, execution_path: str) -> list[str]:
    """Return reasons a provenance block is not acceptable; an empty list means it is complete."""
    if provenance is None:
        return ["provenance missing"]
    problems = []
    if provenance.get("runner_kind") != runner_kind:
        problems.append(f"runner_kind must be {runner_kind!r}, got {provenance.get('runner_kind')!r}")
    if provenance.get("execution_path") != execution_path:
        problems.append(f"execution_path must be {execution_path!r}, got {provenance.get('execution_path')!r}")
    if not isinstance(provenance.get("runner_name"), str) or not provenance.get("runner_name", "").strip():
        problems.append("runner_name missing")
    commit = provenance.get("runner_git_commit")
    if not isinstance(commit, str) or not _HEX_COMMIT.match(commit):
        problems.append("runner_git_commit must be 7-40 lowercase hex characters")
    for field in PAIRED_PROVENANCE_HASH_FIELDS:
        value = provenance.get(field)
        if not isinstance(value, str) or not _HEX_SHA256.match(value):
            problems.append(f"{field} must be 64 lowercase hex characters")
    return problems


def _validate_outcome(raw: dict, side: str) -> tuple[str, bool | None, str | None]:
    if not isinstance(raw, dict) or raw.get("record_type") != OUTCOME_RECORD:
        raise ValueError(f"{side} record is not an {OUTCOME_RECORD} record")
    row_id = _require_nonempty_string(raw.get("row_id"), f"{side} row_id")
    correct = raw.get("correct")
    if correct is not None and not isinstance(correct, bool):
        raise ValueError(f"{side} row {row_id!r}: correct must be true, false or null, got {correct!r}")
    mode = raw.get("mode")
    if mode is not None:
        _require_nonempty_string(mode, f"{side} row {row_id!r} mode")
    return row_id, correct, mode


def _mcnemar_exact_two_sided_p(qat_only: int, integer_only: int) -> float:
    discordant = qat_only + integer_only
    if discordant == 0:
        return 1.0
    smaller = min(qat_only, integer_only)
    tail = sum(math.comb(discordant, count) for count in range(smaller + 1))
    return min(1.0, 2.0 * tail / 2**discordant)


def accuracy_gap(
    qat_rows: list[dict] | None,
    integer_rows: list[dict] | None,
    *,
    qat_provenance: dict | None,
    integer_provenance: dict | None,
    expected_rows: int = EXPECTED_SELECTION_ROWS,
) -> dict:
    """Paired QAT-versus-integer outcomes. Blocked (no counts) unless end-to-end provenance is complete."""
    blocked: list[str] = []
    if integer_rows is None:
        blocked.append("integer inference unavailable: no end-to-end integer runner records")
    blocked += [
        f"qat: {problem}"
        for problem in provenance_problems(
            qat_provenance, runner_kind=QAT_RUNNER_KIND, execution_path=QAT_EXECUTION_PATH
        )
    ]
    blocked += [
        f"integer: {problem}"
        for problem in provenance_problems(
            integer_provenance, runner_kind=INTEGER_RUNNER_KIND, execution_path=INTEGER_EXECUTION_PATH
        )
    ]
    if not blocked:
        blocked += [
            f"paired provenance mismatch on {field}"
            for field in PAIRED_PROVENANCE_HASH_FIELDS
            if qat_provenance[field] != integer_provenance[field]
        ]
    if integer_rows is None or qat_rows is None:
        if qat_rows is None:
            blocked.append("qat inference unavailable: no QAT outcome records")
        return _blocked_gap(blocked)
    if len(qat_rows) != expected_rows or len(integer_rows) != expected_rows:
        raise ValueError(f"expected {expected_rows} rows on each side")
    qat_parsed = [_validate_outcome(row, "qat") for row in qat_rows]
    integer_parsed = [_validate_outcome(row, "integer") for row in integer_rows]
    qat_ids = [row_id for row_id, _c, _m in qat_parsed]
    integer_ids = [row_id for row_id, _c, _m in integer_parsed]
    if len(set(qat_ids)) != len(qat_ids) or len(set(integer_ids)) != len(integer_ids):
        raise ValueError("duplicate row_id within a side")
    if set(qat_ids) != set(integer_ids):
        raise ValueError("QAT and integer row_id sets differ")
    qat_by_id = {row_id: (correct, mode) for row_id, correct, mode in qat_parsed}
    integer_by_id = {row_id: (correct, mode) for row_id, correct, mode in integer_parsed}
    for row_id in qat_by_id:
        if qat_by_id[row_id][1] != integer_by_id[row_id][1]:
            raise ValueError(f"row {row_id!r} is not evaluated in the same mode on both paths")
        for side, by_id in (("qat", qat_by_id), ("integer", integer_by_id)):
            if by_id[row_id][0] is None:
                blocked.append(f"null correctness on {side} row {row_id!r}: unavailable, not false")
    if blocked:
        return _blocked_gap(blocked)
    counts = {"both_correct": 0, "qat_only_correct": 0, "integer_only_correct": 0, "both_wrong": 0}
    for row_id in qat_by_id:
        qat_ok, integer_ok = qat_by_id[row_id][0], integer_by_id[row_id][0]
        if qat_ok and integer_ok:
            counts["both_correct"] += 1
        elif qat_ok:
            counts["qat_only_correct"] += 1
        elif integer_ok:
            counts["integer_only_correct"] += 1
        else:
            counts["both_wrong"] += 1
    rows = len(qat_by_id)
    qat_correct = counts["both_correct"] + counts["qat_only_correct"]
    integer_correct = counts["both_correct"] + counts["integer_only_correct"]
    signed_gap = qat_correct - integer_correct
    discordant_difference = (counts["qat_only_correct"] - counts["integer_only_correct"]) / rows
    variance = (
        counts["qat_only_correct"]
        + counts["integer_only_correct"]
        - (counts["qat_only_correct"] - counts["integer_only_correct"]) ** 2 / rows
    ) / rows**2
    half_width = 1.96 * math.sqrt(max(variance, 0.0))
    return {
        "status": "complete",
        "blocked_reasons": [],
        "rows": rows,
        "qat_correct": qat_correct,
        "integer_correct": integer_correct,
        "paired_counts": counts,
        "signed_gap_rows": signed_gap,
        "absolute_gap_rows": abs(signed_gap),
        "paired_difference_rate": discordant_difference,
        "paired_difference_ci95_wald_approximate": [
            discordant_difference - half_width,
            discordant_difference + half_width,
        ],
        "mcnemar_exact_two_sided_p": _mcnemar_exact_two_sided_p(
            counts["qat_only_correct"], counts["integer_only_correct"]
        ),
        "e044_gate": "run" if signed_gap >= E044_MIN_GAP_ROWS else "skip",
        "e044_gate_rule": f"signed QAT-minus-integer correct rows >= {E044_MIN_GAP_ROWS}",
        "measurement_labels": {"qat": LABELS["qat"], "integer": LABELS["integer"]},
    }


def _blocked_gap(reasons: list[str]) -> dict:
    return {
        "status": "blocked",
        "blocked_reasons": reasons,
        "rows": None,
        "qat_correct": None,
        "integer_correct": None,
        "paired_counts": None,
        "signed_gap_rows": None,
        "absolute_gap_rows": None,
        "paired_difference_rate": None,
        "paired_difference_ci95_wald_approximate": None,
        "mcnemar_exact_two_sided_p": None,
        "e044_gate": "blocked",
        "e044_gate_rule": None,
        "measurement_labels": {"qat": LABELS["qat"], "integer": LABELS["integer"]},
    }
