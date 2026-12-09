"""R16 copy-operator reconstruction from explicit gates and observed logits."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class CopyInspection:
    copy_gate: np.ndarray | None
    context_presence: np.ndarray | None
    per_token_boost: np.ndarray | None
    reconstructed_logit_delta: np.ndarray | None
    observed_logit_delta: np.ndarray | None
    status: str


def inspect_copy_operator(
    *,
    gate_logits: np.ndarray | None,
    context_token_ids: np.ndarray,
    vocabulary_size: int,
    multiplier: float,
    observed_logits_with_copy: np.ndarray | None = None,
    observed_logits_without_copy: np.ndarray | None = None,
) -> CopyInspection:
    """Rebuild cumulative binary token presence and per-position [T,V] boost.

    Missing gate logits explicitly means the operator is unavailable. Observed delta arrays are
    optional; when supplied they are checked against the model-independent reconstruction.
    """
    ids = np.asarray(context_token_ids)
    if ids.ndim != 1 or not np.issubdtype(ids.dtype, np.integer):
        raise ValueError("context_token_ids must be a one-dimensional integer array")
    if vocabulary_size <= 0 or np.any(ids < 0) or np.any(ids >= vocabulary_size):
        raise ValueError("token id is outside the declared vocabulary")
    if not np.isfinite(multiplier) or multiplier < 0:
        raise ValueError("multiplier must be finite and non-negative")
    if gate_logits is None:
        if observed_logits_with_copy is not None or observed_logits_without_copy is not None:
            raise ValueError("observed copy deltas cannot be supplied when the copy operator is unavailable")
        return CopyInspection(None, None, None, None, None, "unavailable")
    gates = np.asarray(gate_logits, dtype=np.float64)
    if gates.shape != (len(ids),) or not np.all(np.isfinite(gates)):
        raise ValueError("gate_logits must be finite and have one value per context position")
    gate = 1.0 / (1.0 + np.exp(-gates))
    presence = np.zeros((len(ids), vocabulary_size), dtype=np.float64)
    seen = np.zeros(vocabulary_size, dtype=np.bool_)
    for position, token_id in enumerate(ids):
        seen[int(token_id)] = True
        presence[position] = seen
    boost = gate[:, None] * float(multiplier) * presence
    observed_delta = None
    if observed_logits_with_copy is not None or observed_logits_without_copy is not None:
        if observed_logits_with_copy is None or observed_logits_without_copy is None:
            raise ValueError("both with-copy and without-copy observed logits are required")
        with_copy = np.asarray(observed_logits_with_copy, dtype=np.float64)
        without_copy = np.asarray(observed_logits_without_copy, dtype=np.float64)
        if with_copy.shape != boost.shape or without_copy.shape != boost.shape:
            raise ValueError(f"observed logits must both have shape {boost.shape}")
        if not np.all(np.isfinite(with_copy)) or not np.all(np.isfinite(without_copy)):
            raise ValueError("observed logits must be finite")
        observed_delta = with_copy - without_copy
    return CopyInspection(gate, presence, boost, boost.copy(), observed_delta, "available")
