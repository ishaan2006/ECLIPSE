"""R17 explicit minGRU recurrence capture and quantization-drift diagnostics."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class MinGRUInspection:
    gate: np.ndarray
    candidate: np.ndarray
    state_before_quantization: np.ndarray
    state_after_quantization: np.ndarray
    state_norm: np.ndarray
    quantization_drift: np.ndarray
    selected_spans: tuple[tuple[int, int], ...]
    selected_dimension_indices: tuple[int, ...]
    state_before_selected: np.ndarray
    state_after_selected: np.ndarray


def _round_half_even(values: np.ndarray) -> np.ndarray:
    return np.rint(values)


def inspect_mingru_recurrence(
    gate: np.ndarray,
    candidate: np.ndarray,
    *,
    initial_state: np.ndarray | None = None,
    quantization_scale: float | None = None,
    code_minimum: int = -128,
    code_maximum: int = 127,
    selected_spans: Sequence[tuple[int, int]] = (),
    selected_dimensions: Sequence[int] | None = None,
) -> MinGRUInspection:
    """Replay time-major steps with an independently inspectable pre/post quantized state.

    Input shapes are [time, dimension]. Each span is a nonempty half-open interval and acts as a
    context reset boundary: recurrence starts from zero at its first position.
    """
    gates = np.asarray(gate, dtype=np.float64)
    candidates = np.asarray(candidate, dtype=np.float64)
    if gates.ndim != 2 or candidates.shape != gates.shape or not np.all(np.isfinite(gates)) or not np.all(
        np.isfinite(candidates)
    ):
        raise ValueError("gate and candidate must be matching finite [time, dimension] arrays")
    time_steps, width = gates.shape
    if np.any(gates < 0.0) or np.any(gates > 1.0):
        raise ValueError("gate values must lie in [0, 1]")
    if (code_minimum, code_maximum) != (int(code_minimum), int(code_maximum)) or code_minimum >= code_maximum:
        raise ValueError("quantization code bounds must be increasing integers")
    if quantization_scale is not None and (not np.isfinite(quantization_scale) or quantization_scale <= 0):
        raise ValueError("quantization_scale must be positive and finite")
    if initial_state is None:
        initial = np.zeros(width, dtype=np.float64)
    else:
        initial = np.asarray(initial_state, dtype=np.float64)
        if initial.shape != (width,) or not np.all(np.isfinite(initial)):
            raise ValueError("initial_state must be a finite vector matching the state width")
    spans = tuple((int(start), int(end)) for start, end in selected_spans)
    previous_end = 0
    for start, end in spans:
        if start < previous_end or start < 0 or end <= start or end > time_steps:
            raise ValueError("selected spans must be ordered, non-overlapping, nonempty, and within the sequence")
        previous_end = end
    dimensions = tuple(range(width)) if selected_dimensions is None else tuple(int(i) for i in selected_dimensions)
    if len(set(dimensions)) != len(dimensions) or any(i < 0 or i >= width for i in dimensions):
        raise ValueError("selected dimensions must be unique valid indices")

    before = np.zeros_like(gates)
    after = np.zeros_like(gates)
    state = initial.copy()
    reset_positions = {start for start, _ in spans}
    for step in range(time_steps):
        if step in reset_positions:
            state.fill(0.0)
        # Keep ordering explicit: update, capture pre-quant state, then optional quantization.
        updated = gates[step] * candidates[step] + (1.0 - gates[step]) * state
        before[step] = updated
        if quantization_scale is None:
            state = updated.copy()
        else:
            codes = np.clip(_round_half_even(updated / quantization_scale), code_minimum, code_maximum)
            state = codes * quantization_scale
        after[step] = state
    return MinGRUInspection(
        gate=gates.copy(),
        candidate=candidates.copy(),
        state_before_quantization=before,
        state_after_quantization=after,
        state_norm=np.linalg.norm(after, axis=1),
        quantization_drift=after - before,
        selected_spans=spans,
        selected_dimension_indices=dimensions,
        state_before_selected=before[:, dimensions].copy(),
        state_after_selected=after[:, dimensions].copy(),
    )
