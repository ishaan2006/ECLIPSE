"""E040a error-gated distillation objective: L' = L + lambda * CE over unmasked tokens whose argmax is wrong [host].

Inputs are per-token tensors. The caller supplies the base loss per token (the current distillation loss, 0.5 KL + 0.5 CE),
so this module does not decide how the base loss is built.

Denominators (declared, returned in the result):
- base term   = sum(mask * base_loss) / sum(mask)                        over all unmasked tokens
- gated term  = sum(gated * CE) / sum(gated), gated = mask * (argmax != target)
                over the wrong unmasked tokens; exactly 0.0 when that subset is empty
- total       = base term + lambda * gated term
"""

from __future__ import annotations

import torch
from torch.nn import functional


def error_gated_objective(
    student_logits: torch.Tensor,
    target_token_ids: torch.Tensor,
    base_loss_per_token: torch.Tensor,
    loss_mask: torch.Tensor,
    gated_coefficient_lambda: float,
) -> dict:
    if student_logits.ndim != 2:
        raise ValueError(f"student_logits must be [tokens, vocabulary], got shape {tuple(student_logits.shape)}")
    token_count, vocabulary_size = student_logits.shape
    for name, tensor in (
        ("target_token_ids", target_token_ids),
        ("base_loss_per_token", base_loss_per_token),
        ("loss_mask", loss_mask),
    ):
        if tensor.shape != (token_count,):
            raise ValueError(f"{name} must have shape ({token_count},), got {tuple(tensor.shape)}")
    if target_token_ids.min() < 0 or target_token_ids.max() >= vocabulary_size:
        raise ValueError(f"target_token_ids must lie in [0, {vocabulary_size}); got a value outside that range")
    if not bool(((loss_mask == 0) | (loss_mask == 1)).all()):
        raise ValueError("loss_mask must contain only 0 and 1")
    if not (gated_coefficient_lambda >= 0.0) or gated_coefficient_lambda == float("inf"):
        raise ValueError(f"gated_coefficient_lambda must be finite and >= 0, got {gated_coefficient_lambda}")

    unmasked = loss_mask.to(student_logits.dtype)
    unmasked_token_count = int(unmasked.sum().item())
    if unmasked_token_count == 0:
        raise ValueError("loss_mask selects no tokens: the base term is undefined")

    per_token_cross_entropy = functional.cross_entropy(student_logits, target_token_ids, reduction="none")
    wrong_argmax = (student_logits.argmax(dim=-1) != target_token_ids).to(student_logits.dtype)
    gated = unmasked * wrong_argmax
    gated_token_count = int(gated.sum().item())

    base_term = (unmasked * base_loss_per_token).sum() / unmasked_token_count
    if gated_token_count == 0:
        gated_term = student_logits.new_zeros(())
    else:
        gated_term = (gated * per_token_cross_entropy).sum() / gated_token_count
    total = base_term + gated_coefficient_lambda * gated_term

    return {
        "total": total,
        "base_term": base_term,
        "gated_term": gated_term,
        "gated_coefficient_lambda": gated_coefficient_lambda,
        "unmasked_token_count": unmasked_token_count,
        "gated_token_count": gated_token_count,
    }
