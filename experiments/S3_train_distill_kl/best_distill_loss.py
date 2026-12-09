"""Seed for S3-Train-3: Masked KL + CE distillation loss on PyTorch MPS (from train/distill_stage3_student.py)."""
from __future__ import annotations

import torch
import torch.nn.functional as F


# EVOLVE-BLOCK-START
def fast_distill_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    targets: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    """Exact drop-in replacement for 0.5 * masked_kl_divergence + 0.5 * masked_cross_entropy_loss."""
    vocab = student_logits.size(-1)
    flat_mask = mask.reshape(-1)
    denom = flat_mask.sum().clamp_min(1.0)
    active_idx = torch.nonzero(flat_mask != 0, as_tuple=True)[0]
    if active_idx.numel() == 0:
        return 0.0 * student_logits.sum()

    s_active = student_logits.reshape(-1, vocab).index_select(0, active_idx)
    t_active = teacher_logits.detach().reshape(-1, vocab).index_select(0, active_idx)
    tgt_active = targets.reshape(-1).index_select(0, active_idx)
    w_active = flat_mask.index_select(0, active_idx)

    teacher_log_probs = F.log_softmax(t_active, dim=-1)
    teacher_probs = teacher_log_probs.exp()
    student_log_probs = F.log_softmax(s_active, dim=-1)

    # 0.5*KL + 0.5*CE per token, sharing the single student_log_probs
    neg_entropy_teacher = (teacher_probs * teacher_log_probs).sum(dim=-1)
    cross_term = (teacher_probs * student_log_probs).sum(dim=-1)
    target_logp = student_log_probs.gather(-1, tgt_active.unsqueeze(-1)).squeeze(-1)
    per_token = 0.5 * (neg_entropy_teacher - cross_term) - 0.5 * target_logp
    return (per_token * w_active).sum() / denom


# EVOLVE-BLOCK-END
