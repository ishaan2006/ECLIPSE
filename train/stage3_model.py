"""Float and fake-quantized Stage 3 operation modules sharing integer-reference semantics."""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
import torch.nn.functional as F
from torch import nn


class FakeQuantInt8(nn.Module):
    """Symmetric signed-int8 fake quantization with a caller-supplied real scale."""

    def __init__(self, scale: float = 1.0) -> None:
        super().__init__()
        if scale <= 0:
            raise ValueError("scale must be positive")
        self.scale = float(scale)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        codes = torch.round(values / self.scale).clamp(-128, 127)
        return codes * self.scale


class MinGRUStep(nn.Module):
    """One convex minGRU state update, gate selects the candidate fraction."""

    def __init__(self, qat: bool = False, activation_scale: float = 1.0) -> None:
        super().__init__()
        self.quant = FakeQuantInt8(activation_scale) if qat else nn.Identity()

    def forward(self, previous: torch.Tensor, candidate: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        previous = self.quant(previous)
        candidate = self.quant(candidate)
        gate = gate.clamp(0.0, 1.0)
        return self.quant(gate * candidate + (1.0 - gate) * previous)


class AttentionWindow(nn.Module):
    """One 128-token causal-window attention operation with Q/K/V fake quantization."""

    def __init__(self, qat: bool = False, activation_scale: float = 1.0) -> None:
        super().__init__()
        self.quant = FakeQuantInt8(activation_scale) if qat else nn.Identity()

    def forward(self, query: torch.Tensor, keys: torch.Tensor, values: torch.Tensor) -> torch.Tensor:
        query, keys, values = self.quant(query), self.quant(keys), self.quant(values)
        if keys.ndim != 2 or values.shape != keys.shape or keys.shape[0] > 128 or keys.shape[1] != query.shape[-1]:
            raise ValueError("attention shapes exceed the 128-token operation contract")
        scores = torch.matmul(keys, query) / 128.0
        weights = torch.softmax(scores, dim=0)
        return self.quant(torch.sum(weights[:, None] * values, dim=0))


class ExpertMLP(nn.Module):
    """Top-1 routed ReLU-squared expert with stable top-32 activation masking."""

    def __init__(self, input_size: int, hidden_size: int, output_size: int, expert_count: int = 6, qat: bool = False) -> None:
        super().__init__()
        self.router = nn.Linear(input_size, expert_count, bias=False)
        self.up = nn.ModuleList(nn.Linear(input_size, hidden_size) for _ in range(expert_count))
        self.down = nn.ModuleList(nn.Linear(hidden_size, output_size) for _ in range(expert_count))
        self.qat = qat
        self.quant = FakeQuantInt8(1.0) if qat else nn.Identity()
        self.observer = None
        self.observer_layer_index = None

    def attach_observer(self, observer: object, layer_index: int) -> None:
        if self.observer is not None:
            raise RuntimeError("an observer is already attached to this FFN")
        self.observer, self.observer_layer_index = observer, layer_index

    def detach_observer(self) -> None:
        self.observer = None
        self.observer_layer_index = None

    def forward(self, values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        values = self.quant(values)
        expert_index = torch.argmax(self.router(values), dim=-1)
        observer = self.observer
        if observer is not None:
            observer.record_routing(self.observer_layer_index, expert_index.detach())
        flat_values = values.reshape(-1, values.shape[-1])
        flat_index = expert_index.reshape(-1)
        outputs = []
        masks = []
        observed_hidden: dict[int, list[torch.Tensor]] | None = {} if observer is not None else None
        observed_selection: dict[int, list[torch.Tensor]] | None = {} if observer is not None else None
        observed_pre_mask: dict[int, list[torch.Tensor]] | None = {} if observer is not None else None
        for row, expert_tensor in zip(flat_values, flat_index, strict=True):
            expert = int(expert_tensor.item())
            pre_mask = torch.relu(self.up[expert](row)).square() / 64.0
            hidden = pre_mask
            count = min(32, hidden.numel())
            indices = torch.argsort(hidden, descending=True, stable=True)[:count]
            mask = torch.zeros_like(hidden)
            mask[indices] = 1.0
            hidden = self.quant(hidden * mask)
            if observer is not None:
                observed_hidden.setdefault(expert, []).append(hidden)
                observed_selection.setdefault(expert, []).append(mask)
                observed_pre_mask.setdefault(expert, []).append(pre_mask)
            outputs.append(self.quant(self.down[expert](hidden)))
            masks.append(mask)
        out = torch.stack(outputs).reshape(*values.shape[:-1], -1)
        mask_out = torch.stack(masks).reshape(*values.shape[:-1], -1)
        if observer is not None:
            flat_index = expert_index.reshape(-1)
            # Legacy modules process individual rows; scatter their captured final down inputs back to [B,T,H].
            for expert in range(len(self.down)):
                final = values.new_zeros((*values.shape[:-1], self.down[expert].in_features))
                selection = torch.zeros_like(final, dtype=torch.bool)
                pre_mask = torch.zeros_like(final)
                rows = torch.nonzero(flat_index == expert, as_tuple=False).flatten()
                if rows.numel():
                    final.reshape(-1, final.shape[-1])[rows] = torch.stack(observed_hidden[expert])
                    selection.reshape(-1, selection.shape[-1])[rows] = torch.stack(observed_selection[expert]).bool()
                    pre_mask.reshape(-1, pre_mask.shape[-1])[rows] = torch.stack(observed_pre_mask[expert])
                observer.record_routed_bank(
                    self.observer_layer_index, expert, final.detach(),
                    stage_values={"pre_mask": pre_mask.detach()}, selection_mask=selection.detach(),
                    quantization={"scale": 1.0, "code_minimum": -128, "code_maximum": 127, "zero_point": 0,
                                  "representation": "signed_int8_scale_1"} if self.qat else None,
                )
        return out, expert_index, mask_out


class ClassFactoredHead(nn.Module):
    """Add 32 class logits to each of 32 within-class token logits."""

    def __init__(self, input_size: int, qat: bool = False) -> None:
        super().__init__()
        self.classes = nn.Linear(input_size, 32)
        self.tokens = nn.Linear(input_size, 32 * 32)
        self.quant = FakeQuantInt8(1.0) if qat else nn.Identity()

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        values = self.quant(values)
        class_logits = self.classes(values)
        token_logits = self.tokens(values).reshape(*values.shape[:-1], 32, 32)
        return self.quant(class_logits.unsqueeze(-1) + token_logits).reshape(*values.shape[:-1], 1024)


class _STERoundFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, values: torch.Tensor) -> torch.Tensor:  # type: ignore[override]
        return torch.round(values)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> torch.Tensor:  # type: ignore[override]
        return grad_output


def _ste_round(values: torch.Tensor) -> torch.Tensor:
    return _STERoundFn.apply(values)


class _MinGRUQATScanFn(torch.autograd.Function):
    """Fused sequence-level autograd Function for the 128-step QAT minGRU recurrence."""

    @staticmethod
    def forward(ctx, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:  # type: ignore[override]
        b_steps = b.unbind(1)
        a_steps = a.unbind(1)
        state = torch.zeros((b.shape[0], b.shape[2]), device=b.device, dtype=b.dtype)
        outputs = []
        for t in range(b.shape[1]):
            state = torch.round(torch.addcmul(b_steps[t], a_steps[t], state))
            outputs.append(state)
        out = torch.stack(outputs, dim=1)
        ctx.save_for_backward(a, out)
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:  # type: ignore[override]
        a, out = ctx.saved_tensors
        go_steps = grad_out.unbind(1)
        a_steps = a.unbind(1)
        seq_len = grad_out.shape[1]
        g = go_steps[-1]
        gb_rev = [g]
        for t in range(seq_len - 2, -1, -1):
            g = torch.addcmul(go_steps[t], a_steps[t + 1], g)
            gb_rev.append(g)
        grad_b = torch.stack(gb_rev[::-1], dim=1)
        grad_a = torch.zeros_like(grad_out)
        grad_a[:, 1:] = grad_b[:, 1:] * out[:, :-1]
        return grad_a, grad_b


def _gpu_dequant_stack(linears: list[PowerOfTwoInt8Linear], qat: bool) -> torch.Tensor:
    """Dequantize a list of PowerOfTwoInt8Linear weights on-device without CPU syncs."""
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
        scale = torch.exp2(shift)
    codes = torch.clamp(_ste_round(w * scale), -127.0, 127.0)
    return codes / scale


class PowerOfTwoInt8Linear(nn.Module):
    """Linear layer with STE INT8 weights and power-of-two per-tensor scale (`2^-shift`)."""

    def __init__(self, in_features: int, out_features: int, qat: bool = True) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.qat = qat
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        nn.init.normal_(self.weight, mean=0.0, std=1.0 / math.sqrt(max(1, in_features)))
        self.register_buffer("frozen_shift", torch.tensor(-1, dtype=torch.int32))

    def current_shift(self) -> int:
        if int(self.frozen_shift.item()) >= 0:
            return int(self.frozen_shift.item())
        with torch.no_grad():
            max_abs = float(self.weight.detach().abs().max().item())
            if not math.isfinite(max_abs) or max_abs <= 1e-8:
                return 8
            raw_shift = math.ceil(math.log2(127.0 / max_abs))
            return int(max(0, min(14, raw_shift)))

    def freeze_power_of_two_shift(self) -> int:
        shift = self.current_shift()
        self.frozen_shift.fill_(shift)
        return shift

    def quantized_int8_weight_and_shift(self) -> tuple[torch.Tensor, int]:
        shift = self.current_shift()
        scale = float(1 << shift)
        codes = torch.clamp(_ste_round(self.weight * scale), -127.0, 127.0)
        return codes, shift

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.qat:
            return F.linear(x, self.weight)
        return F.linear(x, _gpu_dequant_stack([self], True)[0])


class SequenceMinGRULayer(nn.Module):
    """Vectorized sequence-level minGRU layer matching `MinGRUStep` convex recurrence."""

    def __init__(self, width: int, qat: bool = True) -> None:
        super().__init__()
        self.gate_proj = PowerOfTwoInt8Linear(width, width, qat=qat)
        self.cand_proj = PowerOfTwoInt8Linear(width, width, qat=qat)
        self.qat = qat

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, D]
        batch_size, seq_len, width = x.shape
        w_gc = _gpu_dequant_stack([self.gate_proj, self.cand_proj], self.qat).reshape(-1, width)
        g_raw, c_raw = F.linear(x, w_gc).split(width, dim=-1)
        gates = torch.sigmoid(g_raw)
        candidates = torch.tanh(c_raw)
        if self.qat:
            gates = torch.clamp(_ste_round(gates * 255.0), 0.0, 255.0) / 255.0
            candidates = torch.clamp(_ste_round(candidates * 127.0), -128.0, 127.0) / 127.0
            out_127 = _MinGRUQATScanFn.apply(1.0 - gates, gates * candidates * 127.0)
            return x + out_127 * (1.0 / 127.0)

        b_steps = (gates * candidates).unbind(1)
        a_steps = (1.0 - gates).unbind(1)
        state = torch.zeros(batch_size, width, device=x.device, dtype=x.dtype)
        outputs = []
        for t in range(seq_len):
            state = torch.addcmul(b_steps[t], a_steps[t], state)
            outputs.append(state)
        return x + torch.stack(outputs, dim=1)


class SequenceCausalAttentionLayer(nn.Module):
    """Causal self-attention over a 128-token window with KV dim 64."""

    def __init__(self, width: int, kv_dim: int = 64, qat: bool = True) -> None:
        super().__init__()
        self.width = width
        self.kv_dim = kv_dim
        self.qat = qat
        self.q_proj = PowerOfTwoInt8Linear(width, kv_dim, qat=qat)
        self.k_proj = PowerOfTwoInt8Linear(width, kv_dim, qat=qat)
        self.v_proj = PowerOfTwoInt8Linear(width, kv_dim, qat=qat)
        self.o_proj = PowerOfTwoInt8Linear(kv_dim, width, qat=qat)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, D]
        w_qkv = _gpu_dequant_stack([self.q_proj, self.k_proj, self.v_proj], self.qat).reshape(-1, self.width)
        qkv = F.linear(x, w_qkv)
        if self.qat:
            qkv = torch.clamp(_ste_round(qkv * 64.0), -128.0, 127.0) / 64.0
        q, k, v = qkv.split(self.kv_dim, dim=-1)
        attn_out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return x + self.o_proj(attn_out)


class SequenceRoutedExpertMLP(nn.Module):
    """Top-1 routed ReLU-squared expert MLP with optional shared anchor units and hard top-k activation mask."""

    def __init__(
        self,
        width: int,
        hidden_size: int = 256,
        expert_count: int = 4,
        top_k: int = 32,
        shared_anchor_units: int = 0,
        qat: bool = True,
    ) -> None:
        super().__init__()
        self.width = width
        self.hidden_size = hidden_size
        self.expert_count = expert_count
        self.top_k = top_k
        self.shared_anchor_units = shared_anchor_units
        self.routed_units = hidden_size - shared_anchor_units
        self.qat = qat

        self.router = PowerOfTwoInt8Linear(width, expert_count, qat=qat)
        if shared_anchor_units > 0:
            self.anchor_up = PowerOfTwoInt8Linear(width, shared_anchor_units, qat=qat)
            self.anchor_down = PowerOfTwoInt8Linear(shared_anchor_units, width, qat=qat)
        else:
            self.anchor_up = None
            self.anchor_down = None
        self.up = nn.ModuleList(
            PowerOfTwoInt8Linear(width, self.routed_units, qat=qat) for _ in range(expert_count)
        )
        self.down = nn.ModuleList(
            PowerOfTwoInt8Linear(self.routed_units, width, qat=qat) for _ in range(expert_count)
        )
        # Optional observer (None means disabled; no telemetry is created). Not a parameter or buffer.
        self.observer = None
        self.observer_layer_index = None

    def attach_observer(self, observer: object, layer_index: int) -> None:
        """Attach an FFN observer (duck-typed; see tools/ffn_observatory/session.py). Disabled when never attached."""
        if self.observer is not None:
            raise RuntimeError("an observer is already attached to this FFN")
        self.observer = observer
        self.observer_layer_index = layer_index

    def detach_observer(self) -> None:
        self.observer = None
        self.observer_layer_index = None

    def _quantization_description(self) -> dict | None:
        if not self.qat:
            return None
        return {
            "scale": 64.0,
            "code_minimum": 0,
            "code_maximum": 255,
            "zero_point": 0,
            "representation": "unsigned_uint8_codes_scale_64",
        }

    def _apply_relu2_and_topk(
        self, h: torch.Tensor, top_k: int | None = None, stages: dict | None = None
    ) -> torch.Tensor:
        """ReLU squared, optional hard top-k mask, then optional fake quantization.

        When ``stages`` is a dict, the intermediate tensors are stored (detached) under "pre_mask", "masked",
        "selection" and "pre_clamp_codes" without changing the computed values.
        """
        k = self.top_k if top_k is None else top_k
        act = torch.relu(h).square()
        if stages is not None:
            stages["pre_mask"] = act.detach()
        if stages is not None:
            stages["selection"] = None  # stays None when no top-k mask is applied (selection not captured)
        if k > 0 and k < act.shape[-1]:
            _, top_indices = torch.topk(act, k=k, dim=-1, largest=True, sorted=False)
            mask = torch.zeros_like(act)
            mask.scatter_(-1, top_indices, 1.0)
            act = act * mask
            if stages is not None:
                stages["selection"] = mask.bool()
        if stages is not None:
            stages["masked"] = act.detach()
        if self.qat:
            pre_clamp = _ste_round(act * 64.0)
            if stages is not None:
                stages["pre_clamp_codes"] = pre_clamp.detach()
            act = torch.clamp(pre_clamp, 0.0, 255.0) / 64.0
        return act

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, D]
        observer = self.observer
        if observer is None and self.anchor_up is None:
            bsz, seq_len, width = x.shape
            m_tokens = bsz * seq_len
            n_exp = self.expert_count
            x_flat = x.reshape(m_tokens, width)

            rw = _gpu_dequant_stack([self.router], self.qat)[0]
            router_logits = F.linear(x_flat, rw)
            router_probs = torch.softmax(router_logits, dim=-1)
            expert_idx = torch.argmax(router_logits, dim=-1)
            one_hot = F.one_hot(expert_idx, num_classes=n_exp).to(x.dtype)
            ste_gate = one_hot + (router_probs - router_probs.detach())

            if self.routed_units == width:
                dq_pair = _gpu_dequant_stack(list(self.up) + list(self.down), self.qat)
                up_w, down_w = dq_pair[:n_exp], dq_pair[n_exp:]
            else:
                up_w = _gpu_dequant_stack(list(self.up), self.qat)
                down_w = _gpu_dequant_stack(list(self.down), self.qat)
            up_all = torch.bmm(x_flat.unsqueeze(0).expand(n_exp, m_tokens, width), up_w.transpose(-1, -2))

            act = torch.relu(up_all)
            act = act * act
            if 0 < self.top_k < act.shape[-1]:
                top_vals, top_idx = torch.topk(act, k=self.top_k, dim=-1, largest=True, sorted=False)
                if self.qat:
                    top_vals = torch.clamp(_ste_round(top_vals * 64.0), 0.0, 255.0) / 64.0
                act = torch.zeros_like(act).scatter_(-1, top_idx, top_vals)
            elif self.qat:
                act = torch.clamp(_ste_round(act * 64.0), 0.0, 255.0) / 64.0

            down_all = torch.bmm(act, down_w.transpose(-1, -2))
            routed_out = (down_all * ste_gate.t().unsqueeze(-1)).sum(dim=0)
            return (x_flat + routed_out).reshape(bsz, seq_len, width)

        router_logits = self.router(x)
        router_probs = torch.softmax(router_logits, dim=-1)
        expert_idx = torch.argmax(router_logits, dim=-1)  # [B, T]
        observer = self.observer
        if observer is not None:
            observer.record_routing(self.observer_layer_index, expert_idx.detach())
        one_hot = F.one_hot(expert_idx, num_classes=self.expert_count).to(x.dtype)
        # Straight-through router gate so gradients flow into router while forward is hard top-1
        ste_gate = one_hot + (router_probs - router_probs.detach())

        routed_out = torch.zeros_like(x)
        for idx in range(self.expert_count):
            gate_i = ste_gate[..., idx].unsqueeze(-1)  # [B, T, 1]
            if bool((expert_idx == idx).any()):
                stages = {} if observer is not None else None
                h_i = self._apply_relu2_and_topk(self.up[idx](x), stages=stages)
                # ``h_i`` is the actual tensor immediately passed to down[idx].
                if observer is not None:
                    observer.record_routed_bank(
                        self.observer_layer_index, idx, h_i,
                        stage_values=_stage_tensors(stages),
                        selection_mask=stages["selection"],
                        quantization=self._quantization_description(),
                    )
                out_i = self.down[idx](h_i)
                routed_out = routed_out + gate_i * out_i

        if self.anchor_up is not None and self.anchor_down is not None:
            anchor_k = max(1, (self.top_k * self.shared_anchor_units) // self.hidden_size)
            stages = {} if observer is not None else None
            anchor_act = self._apply_relu2_and_topk(self.anchor_up(x), top_k=anchor_k, stages=stages)
            if observer is not None:
                observer.record_anchor_bank(
                    self.observer_layer_index,
                    anchor_act,
                    stage_values=_stage_tensors(stages),
                    selection_mask=stages["selection"],
                    quantization=self._quantization_description(),
                )
            routed_out = routed_out + self.anchor_down(anchor_act)

        return x + routed_out


def _stage_tensors(stages: dict | None) -> dict[str, torch.Tensor]:
    """Stage tensors an observer may reduce: pre-mask, masked and pre-clamp codes (selection is passed separately)."""
    if stages is None:
        return {}
    return {name: stages[name] for name in ("pre_mask", "masked", "pre_clamp_codes") if name in stages}


@dataclass
class Stage3Config:
    vocab_size: int = 1024
    width: int = 256
    num_layers: int = 6
    layer_types: tuple[str, ...] = ("mingru", "mingru", "mingru", "attn", "mingru", "mingru")
    kv_dim: int = 64
    expert_hidden: int = 256
    expert_count: int = 4
    top_k_mask: int = 32
    shared_anchor_units: int = 0
    per_layer_embeddings: bool = False
    per_layer_emb_dim: int = 32
    use_copy_operator: bool = False
    copy_operator_scalar: float = 1.5
    class_factored_head: bool = True
    qat: bool = True
    max_seq_len: int = 128

    def to_dict(self) -> dict:
        data = asdict(self)
        data["layer_types"] = list(self.layer_types)
        return data


class Stage3LanguageModel(nn.Module):
    """End-to-end Stage 3 causal language model supporting pure-attention, hybrid, and pure-recurrent arms."""

    def __init__(self, config: Stage3Config) -> None:
        super().__init__()
        if len(config.layer_types) != config.num_layers:
            raise ValueError("len(layer_types) must equal num_layers")
        self.config = config
        self.token_embedding = nn.Embedding(config.vocab_size, config.width)
        if config.per_layer_embeddings:
            self.layer_embeddings = nn.ModuleList(
                nn.Embedding(config.vocab_size, config.per_layer_emb_dim) for _ in range(config.num_layers)
            )
            self.layer_emb_proj = nn.ModuleList(
                PowerOfTwoInt8Linear(config.per_layer_emb_dim, config.width, qat=config.qat)
                for _ in range(config.num_layers)
            )
        else:
            self.layer_embeddings = None
            self.layer_emb_proj = None

        self.sequence_mixers = nn.ModuleList()
        self.mlps = nn.ModuleList()
        for layer_type in config.layer_types:
            if layer_type == "mingru":
                self.sequence_mixers.append(SequenceMinGRULayer(config.width, qat=config.qat))
            elif layer_type == "attn":
                self.sequence_mixers.append(
                    SequenceCausalAttentionLayer(config.width, kv_dim=config.kv_dim, qat=config.qat)
                )
            else:
                raise ValueError(f"unknown layer_type {layer_type!r}")
            self.mlps.append(
                SequenceRoutedExpertMLP(
                    width=config.width,
                    hidden_size=config.expert_hidden,
                    expert_count=config.expert_count,
                    top_k=config.top_k_mask,
                    shared_anchor_units=config.shared_anchor_units,
                    qat=config.qat,
                )
            )

        self.final_norm = nn.RMSNorm(config.width)
        if config.class_factored_head:
            self.class_head = PowerOfTwoInt8Linear(config.width, 32, qat=config.qat)
            self.token_head = PowerOfTwoInt8Linear(config.width, 1024, qat=config.qat)
            self.dense_head = None
        else:
            self.class_head = None
            self.token_head = None
            self.dense_head = PowerOfTwoInt8Linear(config.width, config.vocab_size, qat=config.qat)

        if config.use_copy_operator:
            self.copy_gate = PowerOfTwoInt8Linear(config.width, 1, qat=config.qat)
        else:
            self.copy_gate = None

    def freeze_all_power_of_two_shifts(self) -> None:
        for module in self.modules():
            if isinstance(module, PowerOfTwoInt8Linear):
                module.freeze_power_of_two_shift()

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        # token_ids: [B, T]
        h = self.token_embedding(token_ids)
        for idx, (mixer, mlp) in enumerate(zip(self.sequence_mixers, self.mlps, strict=True)):
            if self.layer_embeddings is not None and self.layer_emb_proj is not None:
                h = h + self.layer_emb_proj[idx](self.layer_embeddings[idx](token_ids))
            h = mixer(h)
            h = mlp(h)
        h = self.final_norm(h)
        if self.config.class_factored_head and self.class_head is not None and self.token_head is not None:
            c_logits = self.class_head(h)  # [B, T, 32]
            t_logits = self.token_head(h).reshape(*h.shape[:-1], 32, 32)
            logits = (c_logits.unsqueeze(-1) + t_logits).reshape(*h.shape[:-1], 1024)
        else:
            assert self.dense_head is not None
            logits = self.dense_head(h)

        if self.copy_gate is not None:
            # Weight-free copy boost over tokens that appeared earlier in the prompt/context
            gate = torch.sigmoid(self.copy_gate(h))  # [B, T, 1]
            # Build causal occurrence history in vocabulary space
            one_hot_history = F.one_hot(token_ids, num_classes=self.config.vocab_size).to(h.dtype)
            # Cumulative presence before or at position t
            context_presence = torch.clamp(torch.cumsum(one_hot_history, dim=1), 0.0, 1.0)
            logits = logits + gate * self.config.copy_operator_scalar * context_presence

        return logits

