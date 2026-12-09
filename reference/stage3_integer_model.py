"""Deterministic fixed-point greedy reference for exported Stage 3 integer IR.

This runtime uses Q7 signed activations, Q6 nonnegative expert activations,
Q4 projection inputs to sigmoid/tanh/softmax tables, and the frozen power of
two weight shifts carried by the exporter. It intentionally rejects variants
outside the frozen six-layer Stage 3 architecture.
"""
from __future__ import annotations

import json
import math
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from reference.stage3_shift_requantization import (
    divide_round_half_up_away_from_zero,
)
from reference.validate_eclipse_ir import read_tensor_as_numpy, validate_eclipse_ir


def _clip(value: int, low: int = -128, high: int = 127) -> int:
    return max(low, min(high, int(value)))


def _clip16(value: int) -> int:
    return max(-32768, min(32767, int(value)))


def _requant(value: int, shift: int) -> int:
    return divide_round_half_up_away_from_zero(int(value), 1 << shift)


def _div_round_vec(num: np.ndarray, den: int) -> np.ndarray:
    """Vectorized bit-exact divide_round_half_up_away_from_zero for int64 arrays."""
    rounded = (np.abs(num) + (den >> 1)) // den
    return np.where(num < 0, -rounded, rounded)


def _requant_vec(num: np.ndarray, shift: int) -> np.ndarray:
    """Vectorized bit-exact _requant for int64 arrays and nonnegative shift."""
    if shift == 0:
        return num
    half = 1 << (shift - 1)
    rounded = (np.abs(num) + half) >> shift
    return np.where(num < 0, -rounded, rounded)


class IntegerStage3Model:
    """Load a validated exported model and provide full forward/greedy decode."""

    SUPPORTED_CONFIGS = (
        (256, 6, 32, 128, ("mingru", "mingru", "mingru", "attn", "mingru", "mingru")),
        (160, 4, 16, 64, ("mingru", "mingru", "attn", "mingru")),
        (160, 4, 16, 96, ("mingru", "attn", "mingru", "attn")),
    )

    def __init__(self, metadata: dict, blob: bytes):
        validate_eclipse_ir(metadata, len(blob))
        self.config = metadata.get("stage3_config", {})
        expected_base = {
            "vocab_size": 1024, "kv_dim": 64, "expert_count": 4,
            "shared_anchor_units": 0, "per_layer_embeddings": False,
            "use_copy_operator": True, "class_factored_head": True,
            "qat": True,
        }
        for key, value in expected_base.items():
            if self.config.get(key) != value:
                raise ValueError(f"unsupported Stage3Config {key}={self.config.get(key)!r}; expected {value!r}")
        cfg_tuple = (
            self.config.get("width"),
            self.config.get("num_layers"),
            self.config.get("top_k_mask"),
            self.config.get("max_seq_len"),
            tuple(self.config.get("layer_types", ())),
        )
        if cfg_tuple not in self.SUPPORTED_CONFIGS or self.config.get("expert_hidden") != self.config.get("width"):
            raise ValueError(f"unsupported Stage3Config dimensions: {cfg_tuple!r}")
        self.layer_types = cfg_tuple[4]
        self.top_k_mask = int(self.config["top_k_mask"])
        self.width = int(self.config["width"])
        records = {}
        for layer in metadata["layers"]:
            values = {t["tensor_name"]: read_tensor_as_numpy(blob, t) for t in layer["tensors"]}
            records[layer["layer_name"]] = (layer, values)
        self.p = records
        self.tables = metadata.get("activation_tables", {})
        for name in ("sigmoid_u8", "exp_u8"):
            table = self.tables.get(name, [])
            if len(table) != 256 or any(type(v) is not int or not 0 <= v <= 255 for v in table):
                raise ValueError(f"missing or malformed frozen activation table {name}")
        self.tanh_table = [max(-128, min(127, divide_round_half_up_away_from_zero(
            (2 * self.tables["sigmoid_u8"][_clip(2 * i) + 128] - 255) * 127, 255)))
                           for i in range(-128, 128)]
        self._check_parameter_shapes()
        self.embedding = records["token_embedding"][1]["weights"]
        self.embedding_scale = records["token_embedding"][1]["row_scale_q16"]
        self._init_fast_cache()

    def _init_fast_cache(self) -> None:
        self._sigmoid_u8 = np.asarray(self.tables["sigmoid_u8"], dtype=np.int64)
        self._exp_u8 = np.asarray(self.tables["exp_u8"], dtype=np.int64)
        self._tanh_arr = np.asarray(self.tanh_table, dtype=np.int64)
        self._embedding_i64 = self.embedding.astype(np.int64)
        self._embedding_scale_i64 = self.embedding_scale.astype(np.int64)
        self._final_norm_i64 = self.p["final_norm"][1]["weights"].astype(np.int64)
        self._linear_weights: dict[str, tuple[np.ndarray, int]] = {}
        for layer_name, (_, tensors) in self.p.items():
            w = tensors.get("weights")
            shift_data = tensors.get("shift")
            if w is not None and w.ndim == 2 and shift_data is not None and shift_data.size == 1:
                w_f64_t = np.ascontiguousarray(w.astype(np.float64).T)
                self._linear_weights[layer_name] = (w_f64_t, int(shift_data.reshape(-1)[0]))
        self._cache_ids: tuple[int, ...] = ()
        self._cache_state: dict | None = None
        self._fast_ready = True

    @classmethod
    def from_files(cls, json_path: str | Path, blob_path: str | Path) -> IntegerStage3Model:
        return cls(json.loads(Path(json_path).read_text()), Path(blob_path).read_bytes())

    def _check_parameter_shapes(self) -> None:
        c = self.config
        def shape(name: str) -> tuple[int, ...]:
            if name not in self.p:
                raise ValueError(f"missing exported parameter {name}")
            return tuple(self.p[name][1]["weights"].shape)
        if shape("token_embedding") != (c["vocab_size"], c["width"]):
            raise ValueError("token_embedding shape does not match config")
        if shape("final_norm") != (c["width"],):
            raise ValueError("final_norm shape does not match config")
        for i, kind in enumerate(self.layer_types):
            prefix = f"sequence_mixers.{i}"
            names = ("gate_proj", "cand_proj") if kind == "mingru" else ("q_proj", "k_proj", "v_proj", "o_proj")
            for name in names:
                full = f"{prefix}.{name}"
                if full not in self.p:
                    raise ValueError(f"missing exported parameter {full}")
        for i in range(len(self.layer_types)):
            prefix = f"mlps.{i}"
            needed = [f"{prefix}.router"]
            for e in range(4):
                needed.extend((f"{prefix}.up.{e}", f"{prefix}.down.{e}"))
            for name in needed:
                if name not in self.p:
                    raise ValueError(f"missing exported parameter {name}")
        for name in ("class_head", "token_head", "copy_gate"):
            if name not in self.p:
                raise ValueError(f"missing exported parameter {name}")

    def _linear(self, name: str, x: np.ndarray, *, input_frac: int = 7, output_frac: int = 7) -> np.ndarray:
        _, t = self.p[name]
        w = t["weights"]
        if w.ndim != 2:
            raise ValueError(f"{name}: expected matrix weight")
        shift_data = t.get("shift")
        if shift_data is None or shift_data.size != 1:
            raise ValueError(f"{name}: missing scalar frozen shift")
        shift = int(shift_data.reshape(-1)[0])
        if x.ndim != 1 or x.size != w.shape[1]:
            raise ValueError(f"{name}: input dimension mismatch")
        acc = w.astype(np.int64) @ x.astype(np.int64)
        d = shift + input_frac - output_frac
        scaled = _requant_vec(acc, d) if d >= 0 else (acc << -d)
        return np.clip(scaled, -32768, 32767).astype(np.int16)

    def _linear_batch(self, name: str, x: np.ndarray, *, input_frac: int = 7, output_frac: int = 7) -> np.ndarray:
        """Vectorized batched linear projection returning int64 clipped to int16 range."""
        w_f64_t, shift = self._linear_weights[name]
        acc = (x.astype(np.float64) @ w_f64_t).astype(np.int64)
        d = shift + input_frac - output_frac
        scaled = _requant_vec(acc, d) if d >= 0 else (acc << -d)
        return np.clip(scaled, -32768, 32767)

    def _embed(self, token: int) -> np.ndarray:
        if not 0 <= token < self.config["vocab_size"]:
            raise ValueError("token id out of range")
        code = self.embedding[token].astype(np.int64)
        scale = int(self.embedding_scale[token])
        # Q16 scale times INT8 row code -> real; convert to Q7.
        return np.asarray([_clip16(_requant(int(v) * scale, 16 - 7)) for v in code], dtype=np.int16)

    def _lut(self, value: int, key: str) -> int:
        return int(self.tables[key][_clip(value) + 128])

    def _mingru(self, x: list[np.ndarray], index: int) -> list[np.ndarray]:
        base = f"sequence_mixers.{index}"
        state = np.zeros(self.config["width"], dtype=np.int16)
        out = []
        for residual in x:
            gate_logits = self._linear(f"{base}.gate_proj", residual)
            cand_logits = self._linear(f"{base}.cand_proj", residual)
            gates = [self._lut(_clip(_requant(int(v), 3)), "sigmoid_u8") for v in gate_logits]
            cands = [self.tanh_table[_clip(_requant(int(v), 3)) + 128] for v in cand_logits]
            state = np.asarray([_clip(divide_round_half_up_away_from_zero(
                gates[j] * cands[j] + (255 - gates[j]) * int(state[j]), 255)) for j in range(len(state))], dtype=np.int16)
            out.append(np.asarray([_clip16(int(a) + divide_round_half_up_away_from_zero(int(b) * 128, 127))
                                   for a, b in zip(residual, state)], dtype=np.int16))
        return out

    def _attention(self, x: list[np.ndarray], index: int) -> list[np.ndarray]:
        base = f"sequence_mixers.{index}"
        # QAT explicitly quantizes attention Q/K/V to signed Q6 int8.
        q = [np.asarray([_clip(_requant(int(vv), 1)) for vv in self._linear(f"{base}.q_proj", a)], dtype=np.int16) for a in x]
        k = [np.asarray([_clip(_requant(int(vv), 1)) for vv in self._linear(f"{base}.k_proj", a)], dtype=np.int16) for a in x]
        v = [np.asarray([_clip(_requant(int(vv), 1)) for vv in self._linear(f"{base}.v_proj", a)], dtype=np.int16) for a in x]
        out = []
        for t, residual in enumerate(x):
            # Q6 dot products / sqrt(64), represented as Q4 table inputs.
            scores = [_requant(int(np.dot(q[t].astype(np.int64), row.astype(np.int64))), 11) for row in k[:t + 1]]
            weights = [self._lut(max(-128, min(0, s - max(scores))), "exp_u8") for s in scores]
            den = sum(weights)
            att = np.asarray([_clip(divide_round_half_up_away_from_zero(
                sum(weights[j] * int(v[j][col]) for j in range(t + 1)), den)) for col in range(64)], dtype=np.int16)
            projected = self._linear(f"{base}.o_proj", att, input_frac=6, output_frac=7)
            out.append(np.asarray([_clip16(int(a) + int(b)) for a, b in zip(residual, projected)], dtype=np.int16))
        return out

    def _mlp_one(self, x: np.ndarray, index: int) -> np.ndarray:
        base = f"mlps.{index}"
        scores = self._linear(f"{base}.router", x)
        expert = int(np.argmax(scores))  # stable tie to lowest expert
        hidden_pre = self._linear(f"{base}.up.{expert}", x)
        # QAT ReLU² output is Q6, represented as byte magnitudes.
        positive = np.maximum(0, hidden_pre.astype(np.int64))
        selected = np.argsort(-positive, kind="stable")[:getattr(self, "top_k_mask", 32)]
        hidden = np.zeros(positive.size, dtype=np.int16)
        hidden[selected] = np.minimum(255, _requant_vec(positive[selected] ** 2, 8)).astype(np.int16)
        delta = self._linear(f"{base}.down.{expert}", hidden, input_frac=6, output_frac=7)
        return np.clip(x.astype(np.int64) + delta.astype(np.int64), -32768, 32767).astype(np.int16)

    def _mlp_batch(self, h: np.ndarray, index: int) -> np.ndarray:
        base = f"mlps.{index}"
        scores = self._linear_batch(f"{base}.router", h)
        experts = np.argmax(scores, axis=1)
        out = np.empty_like(h)
        for expert in range(4):
            mask = experts == expert
            if not np.any(mask):
                continue
            h_e = h[mask]
            hidden_pre = self._linear_batch(f"{base}.up.{expert}", h_e)
            positive = np.maximum(0, hidden_pre)
            selected = np.argsort(-positive, axis=1, kind="stable")[:, :getattr(self, "top_k_mask", 32)]
            hidden = np.zeros_like(positive)
            row_idx = np.arange(h_e.shape[0])[:, None]
            hidden[row_idx, selected] = np.minimum(255, _requant_vec(positive[row_idx, selected] ** 2, 8))
            delta = self._linear_batch(f"{base}.down.{expert}", hidden, input_frac=6, output_frac=7)
            out[mask] = np.clip(h_e + delta, -32768, 32767)
        return out

    def _forward_fast(
        self,
        ids: list[int],
        *,
        last_only: bool = False,
        prefix_state: dict | None = None,
    ) -> tuple[np.ndarray, dict]:
        """Vectorized bit-exact forward pass supporting full-sequence and prefix-cached incremental steps."""
        n_total = len(ids)
        if not ids or n_total > 128:
            raise ValueError("forward_sequence expects 1..128 tokens")
        for tok in ids:
            if not 0 <= tok < self.config["vocab_size"]:
                raise ValueError("token id out of range")

        if prefix_state is None:
            start = 0
            mingru_states = {i: np.zeros(self.config["width"], dtype=np.int64) for i, k in enumerate(self.layer_types) if k == "mingru"}
            k_cache = None
            v_cache = None
        else:
            start = prefix_state["length"]
            mingru_states = {i: st.copy() for i, st in prefix_state["mingru_states"].items()}
            k_cache = prefix_state["k_cache"]
            v_cache = prefix_state["v_cache"]

        new_ids = ids[start:]
        n_new = len(new_ids)
        idx_arr = np.asarray(new_ids, dtype=np.int64)
        code = self._embedding_i64[idx_arr]
        scale = self._embedding_scale_i64[idx_arr][:, None]
        h = np.clip(_requant_vec(code * scale, 9), -32768, 32767)

        for i, kind in enumerate(self.layer_types):
            if kind == "mingru":
                base = f"sequence_mixers.{i}"
                gate_logits = self._linear_batch(f"{base}.gate_proj", h)
                cand_logits = self._linear_batch(f"{base}.cand_proj", h)
                gates = self._sigmoid_u8[np.clip(_requant_vec(gate_logits, 3), -128, 127) + 128]
                cands = self._tanh_arr[np.clip(_requant_vec(cand_logits, 3), -128, 127) + 128]
                st = mingru_states[i]
                h_out = np.empty_like(h)
                for t in range(n_new):
                    st = np.clip(_div_round_vec(gates[t] * cands[t] + (255 - gates[t]) * st, 255), -128, 127)
                    h_out[t] = np.clip(h[t] + _div_round_vec(st * 128, 127), -32768, 32767)
                mingru_states[i] = st
                h = h_out
            else:
                base = f"sequence_mixers.{i}"
                q_new = np.clip(_requant_vec(self._linear_batch(f"{base}.q_proj", h), 1), -128, 127)
                k_new = np.clip(_requant_vec(self._linear_batch(f"{base}.k_proj", h), 1), -128, 127)
                v_new = np.clip(_requant_vec(self._linear_batch(f"{base}.v_proj", h), 1), -128, 127)
                if k_cache is None:
                    k_all, v_all = k_new, v_new
                else:
                    k_all = np.concatenate((k_cache, k_new), axis=0)
                    v_all = np.concatenate((v_cache, v_new), axis=0)
                k_cache, v_cache = k_all, v_all

                raw_dots = (q_new.astype(np.float64) @ k_all.astype(np.float64).T).astype(np.int64)
                scores = _requant_vec(raw_dots, 11)
                att = np.empty((n_new, 64), dtype=np.int64)
                for t in range(n_new):
                    end = start + t + 1
                    s_t = scores[t, :end]
                    w_t = self._exp_u8[np.clip(s_t - int(s_t.max()), -128, 0) + 128]
                    den = int(w_t.sum())
                    num = (w_t.astype(np.float64) @ v_all[:end].astype(np.float64)).astype(np.int64)
                    att[t] = np.clip(_div_round_vec(num, den), -128, 127)
                projected = self._linear_batch(f"{base}.o_proj", att, input_frac=6, output_frac=7)
                h = np.clip(h + projected, -32768, 32767)
            h = self._mlp_batch(h, i)

        new_state = {
            "length": n_total,
            "mingru_states": mingru_states,
            "k_cache": k_cache,
            "v_cache": v_cache,
        }

        h_head = h[-1:] if last_only else h
        sum_sq = np.sum(h_head * h_head, axis=1)
        denoms = np.asarray(
            [max(1, math.isqrt((int(s) << 24) // self.width + (1 << 15))) for s in sum_sq],
            dtype=np.int64,
        )
        z = np.empty_like(h_head)
        scaled_x = h_head * (128 * self._final_norm_i64[None, :])
        for p_idx in range(h_head.shape[0]):
            z[p_idx] = np.clip(_div_round_vec(scaled_x[p_idx], int(denoms[p_idx])), -32768, 32767)

        c = self._linear_batch("class_head", z)
        t_logits = self._linear_batch("token_head", z)
        logits = np.repeat(c.astype(np.int32), 32, axis=1) + t_logits.astype(np.int32)

        copy_logits = self._linear_batch("copy_gate", z)[:, 0]
        copy_gates = self._sigmoid_u8[np.clip(_requant_vec(copy_logits, 3), -128, 127) + 128]
        boosts = _div_round_vec(copy_gates * 192, 255).astype(np.int32)

        if last_only:
            for tok in set(ids):
                logits[0, tok] += boosts[0]
            return logits[0], new_state

        seen: set[int] = set()
        for p_idx, tok in enumerate(ids):
            seen.add(tok)
            b = int(boosts[p_idx])
            for s_tok in seen:
                logits[p_idx, s_tok] += b
        return logits, new_state

    def forward_sequence(self, token_ids: Sequence[int]) -> np.ndarray:
        """Return Q7 logits for every token position in one integer forward pass."""
        ids = [int(v) for v in token_ids]
        if getattr(self, "_fast_ready", False):
            logits, _ = self._forward_fast(ids, last_only=False)
            return logits
        if not ids or len(ids) > 128:
            raise ValueError("forward_sequence expects 1..128 tokens")
        h = [self._embed(i) for i in ids]
        for i, kind in enumerate(self.layer_types):
            h = self._mingru(h, i) if kind == "mingru" else self._attention(h, i)
            h = [self._mlp_one(v, i) for v in h]
        norm = self.p["final_norm"][1]["weights"].astype(np.int64)
        logits_by_position = []
        for position, hidden in enumerate(h):
            x = hidden.astype(np.int64)
            sum_sq = sum(int(v) * int(v) for v in x)
            denom = max(1, math.isqrt((sum_sq << 24) // len(x) + (1 << 15)))
            z = np.asarray([_clip16(divide_round_half_up_away_from_zero(
                int(x[j]) * 128 * int(norm[j]), denom)) for j in range(self.width)], dtype=np.int16)
            c = self._linear("class_head", z)
            t = self._linear("token_head", z)
            logits = np.asarray([int(c[i // 32]) + int(t[i]) for i in range(1024)], dtype=np.int32)
            copy_logit = int(self._linear("copy_gate", z)[0])
            gate = self._lut(_clip(_requant(copy_logit, 3)), "sigmoid_u8")
            boost = divide_round_half_up_away_from_zero(gate * 192, 255)
            for token in set(ids[:position + 1]):
                logits[token] += boost
            logits_by_position.append(logits)
        return np.stack(logits_by_position)

    def forward(self, token_ids: Sequence[int]) -> np.ndarray:
        """Return the final position's Q7 integer logits."""
        if not getattr(self, "_fast_ready", False):
            return self.forward_sequence(token_ids)[-1]
        ids = [int(v) for v in token_ids]
        ids_tuple = tuple(ids)
        prefix_state = None
        if (
            self._cache_state is not None
            and 0 < len(self._cache_ids) < len(ids_tuple) <= 128
            and ids_tuple[:len(self._cache_ids)] == self._cache_ids
        ):
            prefix_state = self._cache_state
        logits, new_state = self._forward_fast(ids, last_only=True, prefix_state=prefix_state)
        self._cache_ids = ids_tuple
        self._cache_state = new_state
        return logits

    def greedy_decode(self, prompt_tokens: Sequence[int], max_new_tokens: int, *, stop_tokens: Sequence[int] = ()) -> list[int]:
        if type(max_new_tokens) is not int or max_new_tokens < 0:
            raise ValueError("max_new_tokens must be a nonnegative integer")
        context = [int(v) for v in prompt_tokens]
        if not context:
            raise ValueError("prompt_tokens must not be empty")
        result: list[int] = []
        for _ in range(max_new_tokens):
            window = context[-128:]
            logits = self.forward(window)
            token = int(np.argmax(logits))  # NumPy resolves equal maxima to lowest index
            result.append(token)
            if token in stop_tokens:
                break
            context.append(token)
        return result
