"""Batch context: validity and observation masks for one forward batch (contract F02).

Eligibility for an observation is ``validity & observation`` AND actual routed-expert selection. This module
owns only the first part; routing is supplied by the session.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

GENERATION_SCOPES = ("teacher_forced", "execution", "new_positions")
TOKEN_ORIGINS = ("model", "prompt", "runtime")


@dataclass(frozen=True)
class BatchContext:
    """Describes one batch before the model runs.

    valid_mask: [B, T] bool. False marks padding. Never inferred from token IDs (EOS can also be padding).
    observe_mask: [B, T] bool. False excludes a row from the declared observation scope.
    """

    batch_ordinal: int
    sample_ids: tuple[str, ...]
    valid_mask: np.ndarray
    observe_mask: np.ndarray
    phase: str = "teacher_forced_corpus"
    group_label: str | None = None
    token_ids: np.ndarray | None = field(default=None, compare=False)
    scope: str = "teacher_forced"
    original_positions: np.ndarray | None = field(default=None, compare=False)
    token_origins: np.ndarray | None = field(default=None, compare=False)
    runtime_insertion_spans: tuple[tuple[int, int, int], ...] = ()

    def __post_init__(self) -> None:
        if isinstance(self.batch_ordinal, bool) or not isinstance(self.batch_ordinal, int) or self.batch_ordinal < 0:
            raise ValueError(f"batch_ordinal must be a nonnegative integer, got {self.batch_ordinal!r}")
        valid = np.asarray(self.valid_mask)
        observe = np.asarray(self.observe_mask)
        if valid.dtype != np.bool_ or observe.dtype != np.bool_:
            raise ValueError("valid_mask and observe_mask must be boolean arrays")
        if valid.ndim != 2:
            raise ValueError(f"valid_mask must have shape [B, T], got {valid.shape}")
        if observe.shape != valid.shape:
            raise ValueError(f"observe_mask shape {observe.shape} does not match valid_mask {valid.shape}")
        if len(self.sample_ids) != valid.shape[0]:
            raise ValueError(f"{len(self.sample_ids)} sample_ids for batch size {valid.shape[0]}")
        if len(set(self.sample_ids)) != len(self.sample_ids):
            raise ValueError("sample_ids must be unique within a batch")
        if not self.phase:
            raise ValueError("phase must be nonempty")
        if self.scope not in (*GENERATION_SCOPES, "corpus_positions"):
            raise ValueError(f"scope must be one of {GENERATION_SCOPES}, got {self.scope!r}")
        if self.token_ids is not None and np.asarray(self.token_ids).shape != valid.shape:
            raise ValueError("token_ids must have the same [B, T] shape as valid_mask")
        if self.original_positions is not None and np.asarray(self.original_positions).shape != valid.shape:
            raise ValueError("original_positions must have the same [B, T] shape as valid_mask")
        if self.original_positions is not None and not np.issubdtype(np.asarray(self.original_positions).dtype, np.integer):
            raise ValueError("original_positions must contain integer positions")
        if self.token_origins is not None:
            origins = np.asarray(self.token_origins)
            if origins.shape != valid.shape:
                raise ValueError("token_origins must have the same [B, T] shape as valid_mask")
            unknown = set(origins[valid].tolist()) - set(TOKEN_ORIGINS)
            if unknown:
                raise ValueError(f"unknown token origins {sorted(unknown)}; expected values from {TOKEN_ORIGINS}")
        for span in self.runtime_insertion_spans:
            if len(span) != 3:
                raise ValueError("runtime insertion spans must be (batch_row, start, end) triples")
            row, start, end = span
            if not (0 <= row < valid.shape[0] and 0 <= start < end <= valid.shape[1]):
                raise ValueError(f"runtime insertion span {span!r} is outside batch shape {valid.shape}")
            if not np.all(valid[row, start:end]):
                raise ValueError(f"runtime insertion span {span!r} includes invalid/padded positions")
        if valid.shape[1] == 0:
            raise ValueError("batch must have at least one position")

    @property
    def batch_size(self) -> int:
        return int(self.valid_mask.shape[0])

    @property
    def sequence_length(self) -> int:
        return int(self.valid_mask.shape[1])

    def observation_mask(self) -> np.ndarray:
        """Rows that are both valid and in scope: the `v` of the measurement contract."""
        eligible = np.asarray(self.valid_mask) & np.asarray(self.observe_mask)
        return eligible

    def runtime_origin_mask(self) -> np.ndarray:
        """Return valid token rows supplied by a runtime insertion, independent of observation eligibility."""
        if self.token_origins is not None:
            return np.asarray(self.token_origins) == "runtime"
        result = np.zeros(self.valid_mask.shape, dtype=bool)
        for row, start, end in self.runtime_insertion_spans:
            result[row, start:end] = True
        return result & np.asarray(self.valid_mask)


def mark_runtime_insertions(token_origins: np.ndarray, spans: tuple[tuple[int, int, int], ...]) -> np.ndarray:
    """Return a copy of origin labels with each (row, start, end) insertion span marked runtime-origin."""
    origins = np.asarray(token_origins)
    if origins.ndim != 2:
        raise ValueError(f"token_origins must have shape [B, T], got {origins.shape}")
    marked = origins.astype("U7", copy=True)
    for span in spans:
        if len(span) != 3:
            raise ValueError("runtime insertion spans must be (batch_row, start, end) triples")
        row, start, end = span
        if not (0 <= row < marked.shape[0] and 0 <= start < end <= marked.shape[1]):
            raise ValueError(f"runtime insertion span {span!r} is outside batch shape {marked.shape}")
        marked[row, start:end] = "runtime"
    return marked
