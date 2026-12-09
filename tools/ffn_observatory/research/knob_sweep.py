"""R28 predeclared inference knob sweeps with a pre-open protected-input gate. [host]

This module supplies orchestration only: callers provide an evaluator that receives
one row, a knob mapping, and a seed and returns a finite score. Evaluation datasets
must be identified as selection or development data in the frozen spec.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

RESULT_LABEL = "[host]"
RANKING_RULE = "highest_mean_score_then_baseline_then_lexicographic_candidate_id"
SUPPORTED_KNOBS = frozenset({"activation_top_k", "copy_boost_scale", "sampling_temperature"})
PROTECTED_MARKERS = ("final_eval", "final-eval", "finaleval", "protected", "probe")
Evaluator = Callable[[Mapping[str, Any], Mapping[str, Any], int], float]


@dataclass(frozen=True)
class FrozenKnobGrid:
    """Validated immutable grid; its canonical digest detects spec mutation."""

    spec: Mapping[str, Any]
    sha256: str


def _canonical_json(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def freeze_grid(spec: Mapping[str, Any]) -> FrozenKnobGrid:
    """Validate and freeze a grid including exactly one baseline candidate."""
    if not isinstance(spec, Mapping):
        raise TypeError("grid spec must be a mapping")
    frozen = json.loads(_canonical_json(dict(spec)))
    if frozen.get("schema") != "r28-knob-grid-v1":
        raise ValueError("grid schema must be 'r28-knob-grid-v1'")
    if frozen.get("split") not in {"selection", "development"}:
        raise ValueError("R28 grids may use only the selection or development split")
    seeds = frozen.get("seeds")
    if not isinstance(seeds, list) or not seeds or any(type(seed) is not int for seed in seeds):
        raise ValueError("seeds must be a non-empty list of integers")
    if len(set(seeds)) != len(seeds):
        raise ValueError("seeds must be unique")
    candidates = frozen.get("candidates")
    if not isinstance(candidates, list) or not candidates:
        raise ValueError("candidates must be a non-empty list")
    identifiers: set[str] = set()
    baseline_count = 0
    for candidate in candidates:
        if not isinstance(candidate, dict):
            raise TypeError("each candidate must be an object")
        candidate_id = candidate.get("candidate_id")
        if not isinstance(candidate_id, str) or not candidate_id or candidate_id in identifiers:
            raise ValueError("candidate_id values must be unique non-empty strings")
        identifiers.add(candidate_id)
        knobs = candidate.get("knobs")
        if not isinstance(knobs, dict):
            raise TypeError(f"candidate {candidate_id!r} knobs must be an object")
        unsupported = set(knobs) - SUPPORTED_KNOBS
        if unsupported:
            raise ValueError(f"unsupported inference knob(s): {sorted(unsupported)}")
        for name, value in knobs.items():
            if name == "activation_top_k" and (type(value) is not int or value < 0):
                raise ValueError("activation_top_k must be a non-negative integer")
            if name != "activation_top_k" and (
                isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0
            ):
                raise ValueError(f"{name} must be a finite non-negative number")
        if candidate.get("is_baseline") is True:
            baseline_count += 1
            if knobs:
                raise ValueError("baseline candidate must have an empty knobs object")
    if baseline_count != 1:
        raise ValueError(f"grid must include exactly one empty-knob baseline, got {baseline_count}")
    ranking = frozen.get("ranking_rule", RANKING_RULE)
    if ranking != RANKING_RULE:
        raise ValueError(f"unsupported ranking_rule {ranking!r}; expected {RANKING_RULE!r}")
    frozen["ranking_rule"] = ranking
    frozen["frozen"] = True
    encoded = _canonical_json(frozen)
    return FrozenKnobGrid(spec=frozen, sha256=hashlib.sha256(encoded).hexdigest())


def validate_frozen_grid(grid: FrozenKnobGrid) -> None:
    """Fail if a caller mutated the frozen grid after freeze_grid()."""
    if not isinstance(grid, FrozenKnobGrid):
        raise TypeError("grid must be a FrozenKnobGrid created by freeze_grid")
    current = hashlib.sha256(_canonical_json(dict(grid.spec))).hexdigest()
    if current != grid.sha256:
        raise ValueError("frozen grid changed after freeze")


def reject_protected_input_path(path: str | Path) -> None:
    """Conservatively refuse protected-looking paths before any file is opened."""
    normalized = str(path).replace("\\", "/").lower()
    components = normalized.split("/")
    if any(marker in component for marker in PROTECTED_MARKERS for component in components):
        raise PermissionError(f"protected evaluation input refused before open: {path}")


def load_rows(path: str | Path, *, split: str) -> list[dict[str, Any]]:
    """Open only an explicitly allowed split, after a path-name protection check."""
    if split not in {"selection", "development"}:
        raise PermissionError(f"R28 refuses split {split!r}; only selection/development are allowed")
    reject_protected_input_path(path)
    rows: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if line.strip():
                value = json.loads(line)
                if not isinstance(value, dict):
                    raise ValueError(f"input line {line_number} must be a JSON object")
                if value.get("split", split) in {"final_eval", "probe", "protected"}:
                    raise PermissionError(f"protected row declared at input line {line_number}")
                rows.append(value)
    return rows


def run_sweep(grid: FrozenKnobGrid, rows: Sequence[Mapping[str, Any]], evaluator: Evaluator) -> dict[str, Any]:
    """Run every candidate for each seed; rank mean score, preferring baseline on ties."""
    validate_frozen_grid(grid)
    if not rows:
        raise ValueError("sweep input must contain at least one row")
    if not callable(evaluator):
        raise TypeError("evaluator must be callable")
    candidate_records: list[dict[str, Any]] = []
    for candidate in grid.spec["candidates"]:
        run_started = time.perf_counter()
        scores: list[dict[str, Any]] = []
        for seed in grid.spec["seeds"]:
            for row_index, row in enumerate(rows):
                started = time.perf_counter()
                score = evaluator(row, candidate["knobs"], seed)
                elapsed = time.perf_counter() - started
                if isinstance(score, bool) or not isinstance(score, (int, float)) or not math.isfinite(score):
                    raise ValueError(f"evaluator returned a non-finite numeric score for row {row_index}")
                scores.append({"seed": seed, "row_index": row_index, "score": float(score),
                               "elapsed_seconds": elapsed})
        mean_score = sum(record["score"] for record in scores) / len(scores)
        candidate_records.append({
            "candidate_id": candidate["candidate_id"], "is_baseline": candidate.get("is_baseline") is True,
            "knobs": candidate["knobs"], "mean_score": mean_score, "scores": scores,
            "elapsed_seconds": time.perf_counter() - run_started,
        })
    ranked = sorted(candidate_records, key=lambda item: (-item["mean_score"], not item["is_baseline"], item["candidate_id"]))
    return {"schema": "r28-knob-sweep-result-v1", "measurement_label": RESULT_LABEL,
            "grid_sha256": grid.sha256, "split": grid.spec["split"], "ranking_rule": grid.spec["ranking_rule"],
            "winner_candidate_id": ranked[0]["candidate_id"], "candidates": candidate_records,
            "elapsed_seconds": sum(item["elapsed_seconds"] for item in candidate_records)}


def write_result(result: Mapping[str, Any], output_path: str | Path) -> None:
    """Persist a result document as JSON."""
    Path(output_path).write_bytes(_canonical_json(dict(result)) + b"\n")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validate-grid", type=Path, required=True, help="validate and fingerprint a predeclared grid JSON")
    args = parser.parse_args(argv)
    try:
        raw = json.loads(args.validate_grid.read_text(encoding="utf-8"))
        frozen = freeze_grid(raw)
    except (OSError, ValueError, TypeError, json.JSONDecodeError) as exc:
        parser.error(str(exc))
    print(json.dumps({"grid_sha256": frozen.sha256, "candidate_count": len(frozen.spec["candidates"]),
                      "ranking_rule": frozen.spec["ranking_rule"]}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
