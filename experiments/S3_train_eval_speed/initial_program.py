"""Seed for S3-Train-Eval: Fast evaluate_bot_token_loss on PyTorch MPS (from train/stage3_dataset.py)."""
from __future__ import annotations

import torch
import torch.nn.functional as F

from train.stage3_dataset import EncodedChatExample


# EVOLVE-BLOCK-START
def fast_evaluate_bot_token_loss(
    model: torch.nn.Module,
    examples: list[EncodedChatExample],
    seq_len: int,
    device: str,
) -> float:
    """Exact drop-in replacement for evaluate_bot_token_loss."""
    model.eval()
    total_nll = 0.0
    total_tokens = 0.0
    for ex in examples:
        t_len = min(seq_len, len(ex.token_ids) - 1)
        if t_len <= 0:
            continue
        inp = torch.tensor([ex.token_ids[:t_len]], dtype=torch.long, device=device)
        tgt = torch.tensor([ex.token_ids[1 : t_len + 1]], dtype=torch.long, device=device)
        msk = torch.tensor([ex.loss_mask[1 : t_len + 1]], dtype=torch.float32, device=device)
        logits = model(inp)
        per_tok = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), tgt.reshape(-1), reduction="none")
        total_nll += float((per_tok * msk.reshape(-1)).sum().item())
        total_tokens += float(msk.sum().item())
    model.train()
    return total_nll / max(1.0, total_tokens)


# EVOLVE-BLOCK-END
