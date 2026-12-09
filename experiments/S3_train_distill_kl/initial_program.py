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
    teacher_probs = F.softmax(teacher_logits.detach(), dim=-1)
    teacher_log_probs = F.log_softmax(teacher_logits.detach(), dim=-1)
    student_log_probs = F.log_softmax(student_logits, dim=-1)
    kl_per_token = torch.sum(teacher_probs * (teacher_log_probs - student_log_probs), dim=-1)
    denom = mask.sum().clamp_min(1.0)
    kl_loss = (kl_per_token * mask).sum() / denom

    flat_logits = student_logits.reshape(-1, student_logits.size(-1))
    flat_targets = targets.reshape(-1)
    flat_mask = mask.reshape(-1)
    ce_per_token = F.cross_entropy(flat_logits, flat_targets, reduction="none")
    ce_loss = (ce_per_token * flat_mask).sum() / flat_mask.sum().clamp_min(1.0)
    return 0.5 * kl_loss + 0.5 * ce_loss


# EVOLVE-BLOCK-END
