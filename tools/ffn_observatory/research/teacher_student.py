"""Teacher/student distribution and representation comparison primitives."""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class KLResult:
    per_position: torch.Tensor
    mean: torch.Tensor
    token_contexts: str
    tokenizer_mapping: str | None


@dataclass(frozen=True)
class CKAResult:
    value: torch.Tensor | None
    status: str
    observations: int


def teacher_student_kl(
    teacher_logits: torch.Tensor,
    student_logits: torch.Tensor,
    *,
    teacher_tokenizer_id: str,
    student_tokenizer_id: str,
    teacher_context_ids: torch.Tensor,
    student_context_ids: torch.Tensor,
    tokenizer_mapping: str | None = None,
) -> KLResult:
    """Compute full-vocabulary KL(P_teacher || P_student) per position."""
    if teacher_logits.ndim < 2 or student_logits.ndim < 2:
        raise ValueError("logits must include position and vocabulary dimensions")
    if teacher_logits.shape[:-1] != student_logits.shape[:-1]:
        raise ValueError("teacher/student position shapes differ")
    if teacher_logits.shape[-1] != student_logits.shape[-1]:
        raise ValueError("teacher/student vocabularies differ")
    if teacher_tokenizer_id != student_tokenizer_id and not tokenizer_mapping:
        raise ValueError("incompatible tokenizers require an explicit tokenizer_mapping")
    if teacher_context_ids.shape != student_context_ids.shape or not torch.equal(
        teacher_context_ids, student_context_ids
    ):
        raise ValueError("teacher/student token contexts differ")
    if not torch.isfinite(teacher_logits).all() or not torch.isfinite(student_logits).all():
        raise ValueError("logits must be finite")

    teacher_log_probs = torch.log_softmax(teacher_logits.to(torch.float64), dim=-1)
    student_log_probs = torch.log_softmax(student_logits.to(torch.float64), dim=-1)
    teacher_probs = teacher_log_probs.exp()
    per_position = (teacher_probs * (teacher_log_probs - student_log_probs)).sum(dim=-1)
    return KLResult(
        per_position=per_position,
        mean=per_position.mean(),
        token_contexts="identical" if tokenizer_mapping is None else "explicit_mapping",
        tokenizer_mapping=tokenizer_mapping,
    )


def centered_linear_cka(
    first: torch.Tensor,
    second: torch.Tensor,
    *,
    first_layer: str,
    second_layer: str,
    first_observation_ids: tuple[str, ...] | None = None,
    second_observation_ids: tuple[str, ...] | None = None,
    degeneracy_tolerance: float = 1e-12,
) -> CKAResult:
    """Centered linear CKA on explicitly matched rows, permitting widths to differ."""
    if not first_layer or not second_layer:
        raise ValueError("both representation layers must be declared")
    if first.ndim != 2 or second.ndim != 2:
        raise ValueError("representations must have shape [observations, features]")
    if first.shape[0] != second.shape[0]:
        raise ValueError("representation observation counts differ")
    if first_observation_ids is not None and second_observation_ids is not None:
        if first_observation_ids != second_observation_ids:
            raise ValueError("representation observation IDs differ")
    elif (first_observation_ids is None) != (second_observation_ids is None):
        raise ValueError("observation IDs must be provided for both representations or neither")
    if not torch.isfinite(first).all() or not torch.isfinite(second).all():
        raise ValueError("representations must be finite")
    if degeneracy_tolerance < 0:
        raise ValueError("degeneracy_tolerance must be non-negative")

    first_centered = first.to(torch.float64) - first.to(torch.float64).mean(dim=0, keepdim=True)
    second_centered = second.to(torch.float64) - second.to(torch.float64).mean(dim=0, keepdim=True)
    cross_squared = torch.linalg.matrix_norm(first_centered.T @ second_centered, ord="fro").square()
    first_squared = torch.linalg.matrix_norm(first_centered.T @ first_centered, ord="fro").square()
    second_squared = torch.linalg.matrix_norm(second_centered.T @ second_centered, ord="fro").square()
    denominator = torch.sqrt(first_squared * second_squared)
    if denominator.item() <= degeneracy_tolerance:
        return CKAResult(value=None, status="undefined_degenerate", observations=first.shape[0])
    score = (cross_squared / denominator).clamp(min=0.0, max=1.0)
    return CKAResult(value=score, status="defined", observations=first.shape[0])
