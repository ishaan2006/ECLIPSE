"""F69 / R69 shuffled-target control generator (E041b) [host].

Each row receives the target of a donor row drawn from the same stratum (split, length bucket). Consequences:
- row count, row order, and every row's length bucket are preserved;
- no donor crosses a split, so protected-split targets never leak into another split's control;
- donors come from a single-cycle (Sattolo) permutation, so a stratum of at least two rows has no row that donates to
  itself. A singleton stratum cannot avoid this; the count is reported as unavoidable_identity_rows.
- accidental correct targets are counted, not hidden: rows whose control target equals their own true target.

Seeded: the same rows and seed reproduce the same controls.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Hashable
from typing import Any

import numpy as np

REQUIRED_ROW_FIELDS = ("row_id", "split", "length_bucket", "target")


def _validated_rows(rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError("shuffled control needs at least one row")
    for row in rows:
        missing = [field for field in REQUIRED_ROW_FIELDS if field not in row]
        if missing:
            raise ValueError(f"row {row.get('row_id')!r} is missing fields {missing}")
    identifiers = [row["row_id"] for row in rows]
    if len(set(identifiers)) != len(identifiers):
        raise ValueError("row_id values must be unique")


def _single_cycle_donor_positions(size: int, random_generator: np.random.Generator) -> list[int]:
    """Sattolo's algorithm: a uniformly random cyclic permutation, so no position maps to itself when size >= 2."""
    donors = list(range(size))
    for position in range(size - 1, 0, -1):
        swap_with = int(random_generator.integers(0, position))
        donors[position], donors[swap_with] = donors[swap_with], donors[position]
    return donors


def make_shuffled_target_control(rows: list[dict[str, Any]], *, seed: int) -> tuple[list[dict[str, Any]], dict]:
    _validated_rows(rows)
    random_generator = np.random.default_rng(seed)

    strata: dict[tuple[Hashable, Hashable], list[int]] = defaultdict(list)
    for index, row in enumerate(rows):
        strata[(row["split"], row["length_bucket"])].append(index)

    donor_index_for_row = [0] * len(rows)
    unavoidable_identity_rows = 0
    for stratum_key in sorted(strata, key=lambda key: (str(key[0]), str(key[1]))):
        member_indices = strata[stratum_key]
        donor_positions = _single_cycle_donor_positions(len(member_indices), random_generator)
        if len(member_indices) == 1:
            unavoidable_identity_rows += 1
        for position, member_index in enumerate(member_indices):
            donor_index_for_row[member_index] = member_indices[donor_positions[position]]

    control_rows = []
    for index, row in enumerate(rows):
        donor = rows[donor_index_for_row[index]]
        control_rows.append({**row, "control_source_row_id": donor["row_id"], "control_target": donor["target"]})

    accidental_correct_targets = sum(1 for row in control_rows if row["control_target"] == row["target"])
    summary = {
        "row_count": len(rows),
        "seed": seed,
        "strata_sizes": {f"{split}|{bucket}": len(indices) for (split, bucket), indices in strata.items()},
        "unavoidable_identity_rows": unavoidable_identity_rows,
        "accidental_correct_targets": accidental_correct_targets,
        "accidental_correct_rate": accidental_correct_targets / len(rows),
        "measurement_label": "[host]",
    }
    return control_rows, summary
