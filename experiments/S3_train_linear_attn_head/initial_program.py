"""Seed for S3-Train-LinearAttnHead: PowerOfTwoInt8Linear, SequenceCausalAttentionLayer, PowerOfTwoClassFactoredHead."""
from __future__ import annotations

import torch
import torch.nn.functional as F

from train.stage3_model import (
    ClassFactoredHead,
    PowerOfTwoInt8Linear,
    SequenceCausalAttentionLayer,
    _ste_round,
)


# EVOLVE-BLOCK-START
def fast_linear_forward(lin: PowerOfTwoInt8Linear, x: torch.Tensor) -> torch.Tensor:
    if not lin.qat:
        return F.linear(x, lin.weight)
    codes, shift = lin.quantized_int8_weight_and_shift()
    dequant = codes / float(1 << shift)
    return F.linear(x, dequant)


def fast_attn_forward(attn: SequenceCausalAttentionLayer, x: torch.Tensor) -> torch.Tensor:
    q = fast_linear_forward(attn.q_proj, x)
    k = fast_linear_forward(attn.k_proj, x)
    v = fast_linear_forward(attn.v_proj, x)
    if attn.qat:
        q = torch.clamp(_ste_round(q * 127.0), -128.0, 127.0) / 127.0
        k = torch.clamp(_ste_round(k * 127.0), -128.0, 127.0) / 127.0
        v = torch.clamp(_ste_round(v * 127.0), -128.0, 127.0) / 127.0
    seq_len = x.shape[1]
    scores = torch.matmul(q, k.transpose(-2, -1)) / (attn.kv_dim ** 0.5)
    causal = torch.triu(torch.full((seq_len, seq_len), float("-inf"), device=x.device, dtype=x.dtype), diagonal=1)
    weights = torch.softmax(scores + causal.unsqueeze(0), dim=-1)
    attn_out = torch.matmul(weights, v)
    return x + fast_linear_forward(attn.o_proj, attn_out)


def fast_head_forward(head: ClassFactoredHead, x: torch.Tensor) -> torch.Tensor:
    x = head.quant(x)
    class_logits = head.classes(x)
    token_logits = head.tokens(x).reshape(*x.shape[:-1], 32, 32)
    return head.quant(class_logits.unsqueeze(-1) + token_logits).reshape(*x.shape[:-1], 1024)


# EVOLVE-BLOCK-END
