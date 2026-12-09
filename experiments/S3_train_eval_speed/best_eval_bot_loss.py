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
    pad_token_id = 2
    batch_size = 64
    items = []
    for ex in examples:
        t_len = min(seq_len, len(ex.token_ids) - 1)
        if t_len > 0:
            items.append((t_len, ex))
    items.sort(key=lambda p: p[0])
    try:
        with torch.inference_mode():
            total_nll = torch.zeros((), dtype=torch.float32, device=device)
            total_tokens = torch.zeros((), dtype=torch.float32, device=device)
            for start in range(0, len(items), batch_size):
                chunk = items[start : start + batch_size]
                max_len = chunk[-1][0]
                n = len(chunk)
                tok = torch.full((n, max_len + 1), pad_token_id, dtype=torch.long)
                msk = torch.zeros((n, max_len), dtype=torch.float32)
                for i, (t_len, ex) in enumerate(chunk):
                    tok[i, : t_len + 1] = torch.tensor(ex.token_ids[: t_len + 1], dtype=torch.long)
                    msk[i, :t_len] = torch.tensor(ex.loss_mask[1 : t_len + 1], dtype=torch.float32)
                tok = tok.to(device)
                msk = msk.to(device)
                logits = model(tok[:, :max_len])
                per_tok = F.cross_entropy(
                    logits.reshape(-1, logits.shape[-1]), tok[:, 1:].reshape(-1), reduction="none"
                )
                total_nll += (per_tok * msk.reshape(-1)).sum()
                total_tokens += msk.sum()
            nll_value = float(total_nll.item())
            token_value = float(total_tokens.item())
    finally:
        model.train()
    return nll_value / max(1.0, token_value)


# EVOLVE-BLOCK-END
