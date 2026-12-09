"""S3-Train-1 Iter 5: exp2 scale, expanded bmm, top-32 QAT before scatter, clean ste_gate."""
from __future__ import annotations

import torch
import torch.nn.functional as F

from train.stage3_model import SequenceRoutedExpertMLP, _ste_round


def _gpu_dequant_pair(up_linears: list, down_linears: list, qat: bool) -> tuple[torch.Tensor, torch.Tensor]:
    all_linears = up_linears + down_linears
    w = torch.stack([m.weight for m in all_linears], dim=0)
    e = len(up_linears)
    if not qat:
        return w[:e], w[e:]
    with torch.no_grad():
        max_abs = w.detach().abs().amax(dim=(-2, -1), keepdim=True)
        raw_shift = torch.ceil(torch.log2(127.0 / max_abs.clamp_min(1e-8)))
        shift = torch.where(max_abs <= 1e-8, torch.full_like(raw_shift, 8.0), raw_shift)
        shift = torch.clamp(shift, 0.0, 14.0)
        frozen = torch.stack([m.frozen_shift for m in all_linears], dim=0).view(-1, 1, 1).to(w.dtype)
        shift = torch.where(frozen >= 0, frozen, shift)
        scale = torch.exp2(shift)
    codes = torch.clamp(_ste_round(w * scale), -127.0, 127.0)
    dq = codes / scale
    return dq[:e], dq[e:]


# EVOLVE-BLOCK-START
def fast_moe_forward(layer: SequenceRoutedExpertMLP, x: torch.Tensor) -> torch.Tensor:
    B, T, D = x.shape
    M = B * T
    E = layer.expert_count
    x_flat = x.reshape(M, D)

    rw = layer.router.weight
    if layer.qat:
        with torch.no_grad():
            ma = rw.detach().abs().amax().clamp_min(1e-8)
            rs = torch.clamp(torch.ceil(torch.log2(127.0 / ma)), 0.0, 14.0)
            f = layer.router.frozen_shift
            s = torch.where(f >= 0, f.to(rw.dtype), rs)
            sc = torch.exp2(s)
        rw = torch.clamp(_ste_round(rw * sc), -127.0, 127.0) / sc

    router_logits = F.linear(x_flat, rw)
    router_probs = torch.softmax(router_logits, dim=-1)
    expert_idx = torch.argmax(router_logits, dim=-1)
    one_hot = F.one_hot(expert_idx, num_classes=E).to(x.dtype)
    ste_gate = one_hot + (router_probs - router_probs.detach())

    up_w, down_w = _gpu_dequant_pair(list(layer.up), list(layer.down), layer.qat)
    up_all = torch.bmm(x_flat.unsqueeze(0).expand(E, M, D), up_w.transpose(-1, -2))

    act = torch.relu(up_all)
    act = act * act
    if 0 < layer.top_k < act.shape[-1]:
        top_vals, top_idx = torch.topk(act, k=layer.top_k, dim=-1, largest=True, sorted=False)
        if layer.qat:
            top_vals = torch.clamp(_ste_round(top_vals * 64.0), 0.0, 255.0) / 64.0
        act = torch.zeros_like(act).scatter_(-1, top_idx, top_vals)
    elif layer.qat:
        act = torch.clamp(_ste_round(act * 64.0), 0.0, 255.0) / 64.0

    down_all = torch.bmm(act, down_w.transpose(-1, -2))
    routed_out = (down_all * ste_gate.t().unsqueeze(-1)).sum(dim=0)
    return (x_flat + routed_out).reshape(B, T, D)


# EVOLVE-BLOCK-END
