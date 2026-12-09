"""S3-Train-1 Iter 3: iter1 contiguous [E, M, H] + einsum ste_gate reduction (zero [E, M, D] temp alloc)."""
from __future__ import annotations

import torch
import torch.nn.functional as F

from train.stage3_model import SequenceRoutedExpertMLP, _ste_round


def _gpu_dequant_weights(linears: list, qat: bool) -> torch.Tensor:
    w = torch.stack([m.weight for m in linears], dim=0)
    if not qat:
        return w
    with torch.no_grad():
        max_abs = w.detach().abs().amax(dim=(-2, -1), keepdim=True)
        raw_shift = torch.ceil(torch.log2(127.0 / max_abs.clamp_min(1e-8)))
        shift = torch.where(max_abs <= 1e-8, torch.full_like(raw_shift, 8.0), raw_shift)
        shift = torch.clamp(shift, 0.0, 14.0)
        frozen = torch.stack([m.frozen_shift for m in linears], dim=0).view(-1, 1, 1).to(w.dtype)
        shift = torch.where(frozen >= 0, frozen, shift)
        scale = torch.pow(2.0, shift)
    codes = torch.clamp(_ste_round(w * scale), -127.0, 127.0)
    return codes / scale


# EVOLVE-BLOCK-START
def fast_moe_forward(layer: SequenceRoutedExpertMLP, x: torch.Tensor) -> torch.Tensor:
    B, T, D = x.shape
    M = B * T
    x_flat = x.reshape(M, D)

    rw = _gpu_dequant_weights([layer.router], layer.qat)[0]
    router_logits = F.linear(x_flat, rw)
    router_probs = torch.softmax(router_logits, dim=-1)
    expert_idx = torch.argmax(router_logits, dim=-1)
    one_hot = F.one_hot(expert_idx, num_classes=layer.expert_count).to(x.dtype)
    ste_gate = one_hot + (router_probs - router_probs.detach())  # [M, E]

    up_w = _gpu_dequant_weights(list(layer.up), layer.qat)
    up_all = torch.matmul(x_flat.unsqueeze(0), up_w.transpose(-1, -2))  # [E, M, H]

    act = torch.relu(up_all)
    act = act * act
    if 0 < layer.top_k < act.shape[-1]:
        _, top_idx = torch.topk(act, k=layer.top_k, dim=-1, largest=True, sorted=False)
        mask = torch.zeros_like(act)
        mask.scatter_(-1, top_idx, 1.0)
        act = act * mask
    if layer.qat:
        act = torch.clamp(_ste_round(act * 64.0), 0.0, 255.0) / 64.0

    down_w = _gpu_dequant_weights(list(layer.down), layer.qat)
    down_all = torch.bmm(act, down_w.transpose(-1, -2))  # [E, M, D]

    routed_out = torch.einsum("me,emd->md", ste_gate, down_all)
    return x + routed_out.reshape(B, T, D)


# EVOLVE-BLOCK-END
