"""Seed for S3-Train-2: SequenceMinGRULayer forward on PyTorch MPS (from train/stage3_model.py)."""
from __future__ import annotations

import torch

from train.stage3_model import SequenceMinGRULayer, _ste_round


# EVOLVE-BLOCK-START
def fast_mingru_forward(layer: SequenceMinGRULayer, x: torch.Tensor) -> torch.Tensor:
    """Exact drop-in replacement for SequenceMinGRULayer.forward."""
    gates = torch.sigmoid(layer.gate_proj(x))
    candidates = torch.tanh(layer.cand_proj(x))
    if layer.qat:
        gates = torch.clamp(_ste_round(gates * 255.0), 0.0, 255.0) / 255.0
        candidates = torch.clamp(_ste_round(candidates * 127.0), -128.0, 127.0) / 127.0
    batch_size, seq_len, width = x.shape
    state = torch.zeros(batch_size, width, device=x.device, dtype=x.dtype)
    outputs = []
    for t in range(seq_len):
        g_t = gates[:, t, :]
        c_t = candidates[:, t, :]
        state = g_t * c_t + (1.0 - g_t) * state
        if layer.qat:
            state = torch.clamp(_ste_round(state * 127.0), -128.0, 127.0) / 127.0
        outputs.append(state)
    return x + torch.stack(outputs, dim=1)


# EVOLVE-BLOCK-END
