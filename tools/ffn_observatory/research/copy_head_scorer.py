"""F66 weight-only copy-head scorer (D2.2): rank heads by how strongly their OV circuit maps a token to itself.

No model run, no training. The caller supplies the weight matrices:
- embedding E: [vocab, d_model] (token -> residual stream)
- unembedding U: [vocab, d_model] (residual stream -> logits)
- ov_matrices: [heads, d_model, d_model], the OV circuit of each head acting on the residual stream

For head h, M_h = U @ OV_h @ E.T has shape [vocab, vocab]; column i is the logit vector produced when head h attends to
input token i. Two scores per head:
- diagonal_mean: mean of M_h[i, i] over tokens. Scale-dependent.
- self_argmax_rate: fraction of tokens i for which argmax over output tokens of column i equals i (ties: smallest
  index, numpy argmax). This is the copy-specific score used for ranking.
Ranking: self_argmax_rate descending, then diagonal_mean descending, then head index ascending.

The positional copy score is always reported as unavailable. This architecture has one attention map and no
positional embedding module, so no positional score is computed or guessed.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

COPY_HEAD_SCORER_VERSION = "copy-head-scorer-v1"
POSITIONAL_STATUS_UNAVAILABLE = "unavailable"
POSITIONAL_REASON_UNAVAILABLE = (
    "this architecture has one attention map and no positional embedding module; "
    "no positional copy score is computed"
)


@dataclass(frozen=True)
class HeadCopyScore:
    head: int
    diagonal_mean: float
    self_argmax_rate: float
    positional_score: None


@dataclass(frozen=True)
class CopyHeadReport:
    version: str
    head_scores: tuple[HeadCopyScore, ...]
    ranking: tuple[int, ...]
    positional_status: str
    positional_reason: str


def _finite_float_array(value: object, name: str) -> np.ndarray:
    array = np.asarray(value, dtype=np.float64)
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} contains non-finite values")
    return array


def score_copy_heads(*, embedding: object, unembedding: object, ov_matrices: object) -> CopyHeadReport:
    """Score every head's self-copy tendency from weights alone. Raises ValueError on incompatible dimensions."""
    embedding_array = _finite_float_array(embedding, "embedding")
    unembedding_array = _finite_float_array(unembedding, "unembedding")
    ov_array = _finite_float_array(ov_matrices, "ov_matrices")
    if embedding_array.ndim != 2:
        raise ValueError(f"embedding must have shape [vocab, d_model], got {embedding_array.shape}")
    if unembedding_array.ndim != 2:
        raise ValueError(f"unembedding must have shape [vocab, d_model], got {unembedding_array.shape}")
    if ov_array.ndim != 3:
        raise ValueError(f"ov_matrices must have shape [heads, d_model, d_model], got {ov_array.shape}")
    vocabulary_size, d_model = embedding_array.shape
    if vocabulary_size == 0 or d_model == 0:
        raise ValueError("embedding must be non-empty")
    if unembedding_array.shape[1] != d_model:
        raise ValueError(f"unembedding width {unembedding_array.shape[1]} does not match d_model {d_model}")
    if unembedding_array.shape[0] != vocabulary_size:
        raise ValueError(
            f"unembedding has {unembedding_array.shape[0]} rows but embedding has {vocabulary_size} (vocabulary mismatch)"
        )
    if ov_array.shape[0] == 0:
        raise ValueError("ov_matrices must contain at least one head")
    if ov_array.shape[1:] != (d_model, d_model):
        raise ValueError(f"each OV matrix must be {d_model}x{d_model}, got {ov_array.shape[1:]}")

    head_scores: list[HeadCopyScore] = []
    token_indices = np.arange(vocabulary_size)
    for head in range(ov_array.shape[0]):
        logit_matrix = unembedding_array @ ov_array[head] @ embedding_array.T
        diagonal_mean = float(np.mean(np.diag(logit_matrix)))
        self_argmax_rate = float(np.mean(np.argmax(logit_matrix, axis=0) == token_indices))
        head_scores.append(
            HeadCopyScore(head=head, diagonal_mean=diagonal_mean, self_argmax_rate=self_argmax_rate, positional_score=None)
        )
    ranking = tuple(
        score.head
        for score in sorted(head_scores, key=lambda score: (-score.self_argmax_rate, -score.diagonal_mean, score.head))
    )
    return CopyHeadReport(
        version=COPY_HEAD_SCORER_VERSION,
        head_scores=tuple(head_scores),
        ranking=ranking,
        positional_status=POSITIONAL_STATUS_UNAVAILABLE,
        positional_reason=POSITIONAL_REASON_UNAVAILABLE,
    )
