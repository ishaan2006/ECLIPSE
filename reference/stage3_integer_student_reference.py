"""Bit-exact integer reference for the frozen Stage 3 student (hybrid minGRU/attention/MoE).

Pure numpy and Python ints. No float touches the data path. Floats are used only inside
`build_stage3_student_lookup_tables` to precompute integer tables (rule 9.5.8).

Number formats (full list in docs/stage3_integer_student_reference.md):
  residual stream   int, Q8 (value * 256), must stay inside int16 (FAIL_FAST otherwise)
  matmul input      int8, one power-of-two shift per vector chosen from its peak (dynamic)
  weights           int8 codes in -127..127 with a per-matrix power-of-two shift (real = code / 2^shift)
  expert hidden     uint8, value * 64 (matches the QAT ReLU-squared quantizer)
  logits            int, Q8
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from reference.fnv1a_32 import fnv1a_32
from reference.stage3_shift_requantization import build_stage3_activation_tables, divide_round_half_up_away_from_zero

RESIDUAL_FRACTIONAL_BITS = 8
RESIDUAL_ABSOLUTE_LIMIT = (1 << 15) - 1
EMBEDDING_FRACTIONAL_BITS = 4
NORM_WEIGHT_FRACTIONAL_BITS = 8
SIGMOID_INPUT_FRACTIONAL_BITS = 4
TANH_INPUT_FRACTIONAL_BITS = 5
ATTENTION_ACTIVATION_FRACTIONAL_BITS = 6
EXPERT_HIDDEN_FRACTIONAL_BITS = 6
LOGIT_FRACTIONAL_BITS = 8
ATTENTION_SCORE_SHIFT = 11  # q8.k8 / (64*64*sqrt(64)) = dot / 2^15; Q4 index = dot / 2^11
MINGRU_STATE_TO_RESIDUAL_MULTIPLIER = 33026  # round(2^14 * 256 / 127)
MINGRU_STATE_TO_RESIDUAL_SHIFT = 14
COPY_BOOST_NUMERATOR_Q8 = 384  # 1.5 * 256
SIGNED_24_BIT_LIMIT = (1 << 23) - 1
EXPERT_TOP_K = 32
MAXIMUM_CONTEXT_TOKENS = 128
VOCABULARY_SIZE = 1024
MODEL_WIDTH = 256
ATTENTION_DIMENSION = 64
CLASS_COUNT = 32


def round_shift_right_ties_away_from_zero(value: int, shift: int) -> int:
    if shift < 0:
        raise ValueError(f"shift {shift} must be non-negative")
    return divide_round_half_up_away_from_zero(int(value), 1 << shift)


def round_shift_right_array(values: np.ndarray, shift: int) -> np.ndarray:
    """Section 9.5: add positive half then arithmetic right shift (ties to +infinity)."""
    if shift < 0:
        raise ValueError(f"shift {shift} must be non-negative")
    values = values.astype(np.int64)
    if shift == 0:
        return values
    return (values + (1 << (shift - 1))) >> shift


def rescale_by_power_of_two_array(values: np.ndarray, left_shift: int) -> np.ndarray:
    """Multiply by 2^left_shift; right shifts add positive half before shifting."""
    if left_shift >= 0:
        return values.astype(np.int64) << left_shift
    return round_shift_right_array(values, -left_shift)


def build_stage3_student_lookup_tables() -> dict[str, list[int]]:
    """Byte tables indexed by (signed int8 index + 128). Floats only precompute the entries."""
    base = build_stage3_activation_tables()
    tanh_int8 = [
        max(-128, min(127, math.floor(127.0 * math.tanh(index / float(1 << TANH_INPUT_FRACTIONAL_BITS)) + 0.5)))
        for index in range(-128, 128)
    ]
    return {"sigmoid_u8": base["sigmoid_u8"], "exp_u8": base["exp_u8"], "tanh_i8": tanh_int8}


def integer_square_root(value: int) -> int:
    if value < 0:
        raise ValueError(f"cannot take square root of negative {value}")
    return math.isqrt(value)


def quantize_vector_to_int8_with_dynamic_shift(values: np.ndarray) -> tuple[np.ndarray, int]:
    """Smallest power-of-two shift so the rounded vector fits int8; returns (int8 vector, shift)."""
    peak = int(np.max(np.abs(values))) if values.size else 0
    shift = 0
    while round_shift_right_ties_away_from_zero(peak, shift) > 127:
        shift += 1
    return round_shift_right_array(values, shift).astype(np.int64), shift


def int8_matrix_vector_product(codes_int8: np.ndarray, vector_int8: np.ndarray) -> np.ndarray:
    """int8 x int8 dot products with the 24-bit accumulator bound enforced (FAIL_FAST)."""
    if codes_int8.shape[1] != vector_int8.shape[0]:
        raise ValueError(f"shape mismatch {codes_int8.shape} vs {vector_int8.shape}")
    if codes_int8.shape[1] > 520:
        raise ValueError(f"{codes_int8.shape[1]} inputs exceed the 24-bit accumulator bound")
    if np.any(np.abs(codes_int8.astype(np.int64)) > 127) or np.any(vector_int8 < -128) or np.any(vector_int8 > 255):
        raise ValueError("matrix/vector outside INT8 x INT8-or-UINT8 range")
    accumulators = codes_int8.astype(np.int64) @ vector_int8.astype(np.int64)
    if np.any(np.abs(accumulators) > SIGNED_24_BIT_LIMIT):
        raise OverflowError("accumulator exceeded signed 24-bit range")
    return accumulators


def project_to_fixed_point(
    codes_int8: np.ndarray, weight_shift: int, input_int8: np.ndarray, input_shift: int,
    input_fractional_bits: int, output_fractional_bits: int,
) -> np.ndarray:
    """real = acc * 2^(input_shift - weight_shift - input_fractional_bits); return it with the requested fraction bits."""
    accumulators = int8_matrix_vector_product(codes_int8, input_int8)
    left_shift = input_shift + output_fractional_bits - weight_shift - input_fractional_bits
    return rescale_by_power_of_two_array(accumulators, left_shift)


def clamp_array(values: np.ndarray, low: int, high: int) -> np.ndarray:
    return np.minimum(np.maximum(values, low), high)


def _div_round_half_up_array(numerators: np.ndarray, denominator: int) -> np.ndarray:
    """Vectorized bit-exact integer divide_round_half_up_away_from_zero for positive denominator."""
    num = numerators.astype(np.int64, copy=False)
    rounded = (np.abs(num) + (denominator // 2)) // denominator
    return np.where(num < 0, -rounded, rounded)


_TABLE_ARRAY_CACHE: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}


def _get_table_arrays(tables: dict[str, list[int]]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    key = id(tables)
    cached = _TABLE_ARRAY_CACHE.get(key)
    if cached is None:
        cached = (
            np.asarray(tables["sigmoid_u8"], dtype=np.int64),
            np.asarray(tables["exp_u8"], dtype=np.int64),
            np.asarray(tables["tanh_i8"], dtype=np.int64),
        )
        if len(_TABLE_ARRAY_CACHE) >= 16:
            _TABLE_ARRAY_CACHE.clear()
        _TABLE_ARRAY_CACHE[key] = cached
    return cached


def rms_normalize_to_residual_format(residual_q8: np.ndarray, norm_weight_q8: np.ndarray) -> np.ndarray:
    """y = x / rms(x) * weight, output Q8. eps (1.2e-7) is below Q8 resolution and omitted."""
    sum_of_squares = int(np.sum(residual_q8.astype(np.int64) ** 2))
    root_16 = integer_square_root(sum_of_squares)  # sqrt(256) * rms_Q8
    if root_16 == 0:
        raise ValueError("cannot RMS-normalize an all-zero vector")
    numerators = residual_q8.astype(np.int64) * norm_weight_q8.astype(np.int64) * 16
    return _div_round_half_up_array(numerators, root_16)


@dataclass
class Stage3StudentIntegerState:
    mingru_states_int8: dict[int, np.ndarray] = field(default_factory=dict)
    attention_keys_int8: list[np.ndarray] = field(default_factory=list)
    attention_values_int8: list[np.ndarray] = field(default_factory=list)
    token_presence: np.ndarray = field(default_factory=lambda: np.zeros(VOCABULARY_SIZE, dtype=bool))
    number_of_tokens_consumed: int = 0


def _check_residual(residual_q8: np.ndarray, where: str) -> None:
    peak = int(np.max(np.abs(residual_q8)))
    if peak > RESIDUAL_ABSOLUTE_LIMIT:
        raise OverflowError(f"residual stream peak {peak} exceeds int16 at {where}")


def _mingru_layer(weights, layer, residual_q8, state, tables):
    input_int8, input_shift = quantize_vector_to_int8_with_dynamic_shift(residual_q8)
    gate_index = clamp_array(project_to_fixed_point(
        weights[f"layer_{layer}_gate_codes_int8"], int(weights[f"layer_{layer}_gate_shift"]),
        input_int8, input_shift, RESIDUAL_FRACTIONAL_BITS, SIGMOID_INPUT_FRACTIONAL_BITS), -128, 127)
    candidate_index = clamp_array(project_to_fixed_point(
        weights[f"layer_{layer}_candidate_codes_int8"], int(weights[f"layer_{layer}_candidate_shift"]),
        input_int8, input_shift, RESIDUAL_FRACTIONAL_BITS, TANH_INPUT_FRACTIONAL_BITS), -128, 127)
    previous = state.mingru_states_int8.get(layer, np.zeros(MODEL_WIDTH, dtype=np.int64))
    sigmoid_arr, _, tanh_arr = _get_table_arrays(tables)
    gates = sigmoid_arr[gate_index + 128]
    cands = tanh_arr[candidate_index + 128]
    new_state = clamp_array(_div_round_half_up_array(gates * cands + (255 - gates) * previous, 255), -128, 127)
    state.mingru_states_int8[layer] = new_state
    products = new_state * MINGRU_STATE_TO_RESIDUAL_MULTIPLIER + (1 << (MINGRU_STATE_TO_RESIDUAL_SHIFT - 1))
    return residual_q8 + (products >> MINGRU_STATE_TO_RESIDUAL_SHIFT)


def _attention_layer(weights, layer, residual_q8, state, tables):
    input_int8, input_shift = quantize_vector_to_int8_with_dynamic_shift(residual_q8)

    def projection(name: str) -> np.ndarray:
        return clamp_array(project_to_fixed_point(
            weights[f"layer_{layer}_{name}_codes_int8"], int(weights[f"layer_{layer}_{name}_shift"]),
            input_int8, input_shift, RESIDUAL_FRACTIONAL_BITS, ATTENTION_ACTIVATION_FRACTIONAL_BITS), -128, 127)

    query, key, value = projection("query"), projection("key"), projection("value")
    if len(state.attention_keys_int8) >= MAXIMUM_CONTEXT_TOKENS:
        raise ValueError(f"context exceeds {MAXIMUM_CONTEXT_TOKENS} tokens")
    state.attention_keys_int8.append(key)
    state.attention_values_int8.append(value)
    keys = np.stack(state.attention_keys_int8)
    values = np.stack(state.attention_values_int8)
    scores = round_shift_right_array(keys @ query, ATTENTION_SCORE_SHIFT)
    deltas = clamp_array(scores - int(np.max(scores)), -128, 0)
    _, exp_arr, _ = _get_table_arrays(tables)
    exp_weights = exp_arr[deltas + 128]
    total_weight = int(np.sum(exp_weights))
    if total_weight <= 0:
        raise ValueError("attention weights must have positive sum")
    weighted = exp_weights @ values
    attended = clamp_array(_div_round_half_up_array(weighted, total_weight), -128, 127)
    output_accumulators = int8_matrix_vector_product(weights[f"layer_{layer}_output_codes_int8"], attended)
    shift = int(weights[f"layer_{layer}_output_shift"]) + ATTENTION_ACTIVATION_FRACTIONAL_BITS - RESIDUAL_FRACTIONAL_BITS
    return residual_q8 + rescale_by_power_of_two_array(output_accumulators, -shift)


def _expert_layer(weights, layer, residual_q8):
    input_int8, input_shift = quantize_vector_to_int8_with_dynamic_shift(residual_q8)
    router_scores = int8_matrix_vector_product(weights[f"layer_{layer}_router_codes_int8"], input_int8)
    expert = int(np.argmax(router_scores))  # first maximum wins
    up_shift = int(weights[f"layer_{layer}_up_shift"][expert])
    up_accumulators = int8_matrix_vector_product(weights[f"layer_{layer}_up_codes_int8"][expert], input_int8)
    # real = acc * 2^(input_shift - up_shift - 8); hidden = round(64 * relu(real)^2)
    squared_shift = 2 * (up_shift + RESIDUAL_FRACTIONAL_BITS - input_shift) - EXPERT_HIDDEN_FRACTIONAL_BITS
    positive = np.maximum(up_accumulators, 0)
    squares = positive * positive
    hidden = clamp_array(rescale_by_power_of_two_array(squares, -squared_shift), 0, 255)
    keep = np.argsort(-positive, kind="stable")[:EXPERT_TOP_K]  # ties keep the lowest index
    masked = np.zeros_like(hidden)
    masked[keep] = hidden[keep]
    down_accumulators = int8_matrix_vector_product(weights[f"layer_{layer}_down_codes_int8"][expert], masked)
    down_shift = int(weights[f"layer_{layer}_down_shift"][expert]) + EXPERT_HIDDEN_FRACTIONAL_BITS - RESIDUAL_FRACTIONAL_BITS
    return residual_q8 + rescale_by_power_of_two_array(down_accumulators, -down_shift), expert


def consume_token_and_compute_logits(weights, state: Stage3StudentIntegerState, token_id: int,
                                     tables=None, layer_hash_trace: list[int] | None = None) -> np.ndarray:
    """Advance the model by one token and return Q8 logits (int64, length 1024)."""
    tables = tables if tables is not None else weights["tables"]
    if not 0 <= token_id < VOCABULARY_SIZE:
        raise ValueError(f"token_id {token_id} outside vocabulary")
    if state.number_of_tokens_consumed >= MAXIMUM_CONTEXT_TOKENS:
        raise ValueError(f"context exceeds {MAXIMUM_CONTEXT_TOKENS} tokens")
    residual = rescale_by_power_of_two_array(
        weights["embedding_int8"][token_id].astype(np.int64), RESIDUAL_FRACTIONAL_BITS - EMBEDDING_FRACTIONAL_BITS)
    layer_types = [str(t) for t in weights["layer_types"]]
    for layer, layer_type in enumerate(layer_types):
        if layer_type == "mingru":
            residual = _mingru_layer(weights, layer, residual, state, tables)
        elif layer_type == "attn":
            residual = _attention_layer(weights, layer, residual, state, tables)
        else:
            raise ValueError(f"unknown layer type {layer_type!r}")
        _check_residual(residual, f"mixer {layer}")
        residual, _ = _expert_layer(weights, layer, residual)
        _check_residual(residual, f"expert {layer}")
        if layer_hash_trace is not None:
            layer_hash_trace.append(fnv1a_32(residual.astype("<i4").tobytes()))
    normalized = rms_normalize_to_residual_format(residual, weights["final_norm_weight_q8"])
    head_input, head_shift = quantize_vector_to_int8_with_dynamic_shift(normalized)

    def head(name: str, fractional_bits: int) -> np.ndarray:
        return project_to_fixed_point(
            weights[f"{name}_codes_int8"], int(weights[f"{name}_shift"]), head_input, head_shift,
            RESIDUAL_FRACTIONAL_BITS, fractional_bits)

    class_logits = head("class_head", LOGIT_FRACTIONAL_BITS)
    token_logits = head("token_head", LOGIT_FRACTIONAL_BITS).reshape(CLASS_COUNT, CLASS_COUNT)
    logits = (class_logits[:, None] + token_logits).reshape(VOCABULARY_SIZE)
    state.token_presence[token_id] = True
    copy_index = int(clamp_array(head("copy_gate", SIGMOID_INPUT_FRACTIONAL_BITS), -128, 127)[0])
    copy_gate_u8 = tables["sigmoid_u8"][copy_index + 128]
    boost_q8 = divide_round_half_up_away_from_zero(copy_gate_u8 * COPY_BOOST_NUMERATOR_Q8, 255)
    logits = logits + np.where(state.token_presence, boost_q8, 0)
    if np.any(logits < -(1 << 31)) or np.any(logits >= (1 << 31)):
        raise OverflowError("logits exceed signed INT32 hash format")
    state.number_of_tokens_consumed += 1
    return logits


def argmax_first_maximum_wins(logits: np.ndarray) -> int:
    return int(np.argmax(logits))


def generate_greedy_tokens(weights, prompt_token_ids: list[int], number_of_new_tokens: int,
                           end_token_id: int | None = None) -> tuple[list[int], list[int]]:
    """Greedy decode. Returns (generated ids, fnv1a32 of each step's Q8 logits as little-endian int32)."""
    if number_of_new_tokens < 0:
        raise ValueError("number_of_new_tokens must be non-negative")
    if not prompt_token_ids:
        raise ValueError("prompt must contain at least one token")
    if len(prompt_token_ids) + number_of_new_tokens > MAXIMUM_CONTEXT_TOKENS + 1:
        raise ValueError("prompt plus generation exceeds the 128-token context")
    tables = weights["tables"]
    state = Stage3StudentIntegerState()
    logits = None
    for token in prompt_token_ids:
        logits = consume_token_and_compute_logits(weights, state, token, tables)
    generated: list[int] = []
    logit_hashes: list[int] = []
    for _ in range(number_of_new_tokens):
        logit_hashes.append(fnv1a_32(logits.astype("<i4").tobytes()))
        next_token = argmax_first_maximum_wins(logits)
        generated.append(next_token)
        if end_token_id is not None and next_token == end_token_id:
            break
        if state.number_of_tokens_consumed >= MAXIMUM_CONTEXT_TOKENS:
            break
        logits = consume_token_and_compute_logits(weights, state, next_token, tables)
    return generated, logit_hashes
