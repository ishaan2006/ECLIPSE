"""Difference-of-means residual directions and held-out logit checks (R19) [host]."""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

DIRECTION_VERSION = "r19-direction-v1"


@dataclass(frozen=True)
class DirectionReport:
    direction: tuple[float, ...]
    raw_difference: tuple[float, ...]
    positive_label: int
    normalization: str
    seed: int
    extraction_rows: int
    test_rows: int
    extraction_label_counts: dict[str, int]
    test_label_counts: dict[str, int]
    split_half_cosine: float
    concentration: float
    concentration_k: int
    version: str = DIRECTION_VERSION
    measurement_label: str = "[host]"


def _cosine(left: np.ndarray, right: np.ndarray) -> float:
    denominator = float(np.linalg.norm(left) * np.linalg.norm(right))
    if denominator == 0:
        raise ValueError("zero-norm direction cannot be compared")
    return float(np.dot(left, right) / denominator)


def _mean_difference(features: np.ndarray, labels: np.ndarray, positive_label: int) -> np.ndarray:
    positive = features[labels == positive_label]
    negative = features[labels != positive_label]
    if not len(positive) or not len(negative):
        raise ValueError("each direction half must contain both labels")
    return positive.mean(axis=0) - negative.mean(axis=0)


def find_direction(features, labels, *, seed: int, concentration_k: int, positive_label: int = 1) -> DirectionReport:
    """Find a stratified, split-half-stable unit direction; extraction/test rows are disjoint."""
    x = np.asarray(features, dtype=np.float64)
    y = np.asarray(labels)
    if x.ndim != 2 or x.shape[0] == 0 or x.shape[1] == 0:
        raise ValueError("features must be a non-empty [rows, width] matrix")
    if y.ndim != 1 or len(y) != len(x) or not np.issubdtype(y.dtype, np.integer):
        raise ValueError("labels must be a row-aligned integer vector")
    if not np.isfinite(x).all():
        raise ValueError("features must be finite")
    unique = np.unique(y)
    if len(unique) != 2 or positive_label not in unique:
        raise ValueError("direction finder requires both binary labels including positive_label")
    if isinstance(concentration_k, bool) or not 1 <= concentration_k <= x.shape[1]:
        raise ValueError("concentration_k must be in [1, feature width]")
    rng = np.random.default_rng(seed)
    extracted: list[np.ndarray] = []
    held_out: list[np.ndarray] = []
    for label in unique:
        indices = rng.permutation(np.flatnonzero(y == label))
        if len(indices) < 4:
            raise ValueError("each label needs at least four rows for independent halves and held-out checks")
        # First half estimates direction, second half checks it. Each half is split by class.
        boundary = len(indices) // 2
        extracted.extend(indices[:boundary].tolist())
        held_out.extend(indices[boundary:].tolist())
    extraction_indices = np.asarray(extracted, dtype=int)
    test_indices = np.asarray(held_out, dtype=int)
    rng.shuffle(extraction_indices)
    rng.shuffle(test_indices)
    # Independent extraction halves give a stability estimate, with labels stratified in each half.
    first_half: list[int] = []
    second_half: list[int] = []
    for label in unique:
        group = rng.permutation(extraction_indices[y[extraction_indices] == label])
        cut = len(group) // 2
        if cut < 1 or len(group) - cut < 1:
            raise ValueError("not enough extraction rows per label for split-half stability")
        first_half.extend(group[:cut].tolist())
        second_half.extend(group[cut:].tolist())
    first = _mean_difference(x[first_half], y[first_half], positive_label)
    second = _mean_difference(x[second_half], y[second_half], positive_label)
    raw = _mean_difference(x[extraction_indices], y[extraction_indices], positive_label)
    norm = float(np.linalg.norm(raw))
    if norm == 0:
        raise ValueError("difference-of-means direction has zero norm")
    energy = np.square(raw)
    total_energy = float(energy.sum())
    if total_energy == 0:
        raise ValueError("direction has zero squared-coordinate energy")
    top_energy = np.partition(energy, -concentration_k)[-concentration_k:]
    return DirectionReport(
        direction=tuple((raw / norm).tolist()), raw_difference=tuple(raw.tolist()),
        positive_label=int(positive_label), normalization="unit_l2", seed=int(seed),
        extraction_rows=len(extraction_indices), test_rows=len(test_indices),
        extraction_label_counts={str(int(v)): int(np.sum(y[extraction_indices] == v)) for v in unique},
        test_label_counts={str(int(v)): int(np.sum(y[test_indices] == v)) for v in unique},
        split_half_cosine=_cosine(first, second),
        concentration=float(top_energy.sum() / total_energy), concentration_k=int(concentration_k),
    )


def check_direction_logits(report: DirectionReport, test_features, test_labels) -> dict:
    """Check held-out projection separation; callers must supply only rows reserved for this check."""
    x = np.asarray(test_features, dtype=np.float64)
    y = np.asarray(test_labels)
    direction = np.asarray(report.direction)
    if x.ndim != 2 or x.shape[1] != len(direction) or y.ndim != 1 or len(y) != len(x):
        raise ValueError("test features/labels do not match saved direction")
    if not np.isfinite(x).all() or not np.isfinite(direction).all():
        raise ValueError("test features and direction must be finite")
    if set(np.unique(y)) != {0, 1}:
        raise ValueError("logit check requires binary labels encoded as 0 and 1")
    scores = x @ direction
    positive_mean = float(scores[y == report.positive_label].mean())
    negative_mean = float(scores[y != report.positive_label].mean())
    return {"version": DIRECTION_VERSION, "positive_mean_projection": positive_mean,
            "negative_mean_projection": negative_mean, "difference": positive_mean-negative_mean,
            "test_rows": len(y), "measurement_label": "[host]"}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("features", type=Path, help="JSON with features and labels (synthetic/development only)")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--concentration-k", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    data = json.loads(args.features.read_text())
    report = find_direction(data["features"], data["labels"], seed=args.seed,
                            concentration_k=args.concentration_k)
    args.output.write_text(json.dumps(asdict(report), indent=2) + "\n")
    print(json.dumps({"output": str(args.output), "version": DIRECTION_VERSION, "measurement_label": "[host]"}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
