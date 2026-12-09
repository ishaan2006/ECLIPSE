"""Seed for S3-Train-1: SequenceMoELayer forward on PyTorch MPS (from train/stage3_model.py)."""
from __future__ import annotations

import torch
import torch.nn.functional as F

from train.stage3_model import SequenceRoutedExpertMLP


# EVOLVE-BLOCK-START
def fast_moe_forward(layer: SequenceRoutedExpertMLP, x: torch.Tensor) -> torch.Tensor:
    """Exact drop-in replacement for SequenceRoutedExpertMLP.forward (hard top-1 + STE router)."""
    router_logits = layer.router(x)
    router_probs = torch.softmax(router_logits, dim=-1)
    expert_idx = torch.argmax(router_logits, dim=-1)
    one_hot = F.one_hot(expert_idx, num_classes=layer.expert_count).to(x.dtype)
    ste_gate = one_hot + (router_probs - router_probs.detach())

    routed_out = torch.zeros_like(x)
    for idx in range(layer.expert_count):
        gate_i = ste_gate[..., idx].unsqueeze(-1)
        if bool((expert_idx == idx).any()):
            h_i = layer._apply_relu2_and_topk(layer.up[idx](x))
            out_i = layer.down[idx](h_i)
            routed_out = routed_out + gate_i * out_i
    return x + routed_out


# EVOLVE-BLOCK-END
