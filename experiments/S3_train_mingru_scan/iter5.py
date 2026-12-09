"""S3-Train-2 Iter 5: Drop redundant sigmoid/tanh clamps, fold /255 into pre-scan ops, pre-sized list."""
from __future__ import annotations

import torch
import torch.nn.functional as F

from train.stage3_model import SequenceMinGRULayer


class _STERoundFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor) -> torch.Tensor:  # type: ignore[override]
        return torch.round(x)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> torch.Tensor:  # type: ignore[override]
        return grad_output


def _fast_ste_round(x: torch.Tensor) -> torch.Tensor:
    return _STERoundFn.apply(x)


def _gpu_dequant_pair(g_lin, c_lin, qat: bool) -> torch.Tensor:
    w = torch.stack([g_lin.weight, c_lin.weight], dim=0)
    if not qat:
        return w.reshape(-1, w.shape[-1])
    with torch.no_grad():
        max_abs = w.detach().abs().amax(dim=(-2, -1), keepdim=True)
        raw_shift = torch.ceil(torch.log2(127.0 / max_abs.clamp_min(1e-8)))
        shift = torch.where(max_abs <= 1e-8, torch.full_like(raw_shift, 8.0), raw_shift)
        shift = torch.clamp(shift, 0.0, 14.0)
        frozen = torch.stack([g_lin.frozen_shift, c_lin.frozen_shift], dim=0).view(2, 1, 1).to(w.dtype)
        shift = torch.where(frozen >= 0, frozen, shift)
        scale = torch.exp2(shift)
    codes = torch.clamp(_fast_ste_round(w * scale), -127.0, 127.0)
    return (codes / scale).reshape(-1, w.shape[-1])


# EVOLVE-BLOCK-START
def fast_mingru_forward(layer: SequenceMinGRULayer, x: torch.Tensor) -> torch.Tensor:
    B, T, D = x.shape
    w_gc = _gpu_dequant_pair(layer.gate_proj, layer.cand_proj, layer.qat)
    gc = F.linear(x, w_gc)
    g_raw, c_raw = gc.split(D, dim=-1)
    gates = torch.sigmoid(g_raw)
    candidates = torch.tanh(c_raw)
    if layer.qat:
        gates = torch.clamp(_fast_ste_round(gates * 255.0), 0.0, 255.0) / 255.0
        candidates = torch.clamp(_fast_ste_round(candidates * 127.0), -128.0, 127.0) / 127.0
        b_steps = (gates * candidates * 127.0).unbind(1)
        a_steps = (1.0 - gates).unbind(1)
        s = torch.zeros(B, D, device=x.device, dtype=x.dtype)
        outputs: list[torch.Tensor | None] = [None] * T
        for t in range(T):
            s = _fast_ste_round(torch.addcmul(b_steps[t], a_steps[t], s))
            outputs[t] = s
        return x + torch.stack(outputs, dim=1) * (1.0 / 127.0)  # type: ignore[arg-type]

    b_steps = (gates * candidates).unbind(1)
    a_steps = (1.0 - gates).unbind(1)
    state = torch.zeros(B, D, device=x.device, dtype=x.dtype)
    outputs = [None] * T
    for t in range(T):
        state = torch.addcmul(b_steps[t], a_steps[t], state)
        outputs[t] = state
    return x + torch.stack(outputs, dim=1)  # type: ignore[arg-type]


# EVOLVE-BLOCK-END
