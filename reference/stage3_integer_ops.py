"""Integer reference operations for the Stage 3 recurrent-attention chat model."""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from reference.stage3_shift_requantization import build_stage3_activation_tables, divide_round_half_up_away_from_zero

INT8_MIN = -128
INT8_MAX = 127
U8_MAX = 255


def _int8_array(values: Sequence[int] | np.ndarray, *, name: str) -> np.ndarray:
    array = np.asarray(values)
    if array.ndim == 0 or (array.size and not np.issubdtype(array.dtype, np.integer)):
        raise TypeError(f"{name} must be an integer array")
    if np.any(array < INT8_MIN) or np.any(array > INT8_MAX):
        raise ValueError(f"{name} values must fit signed int8")
    return array.astype(np.int16, copy=False)


def min_gru_step(previous: int, candidate: int, gate_u8: int) -> int:
    """Blend signed-int8 state/candidate with an unsigned Q0.8 gate."""
    if not INT8_MIN <= previous <= INT8_MAX or not INT8_MIN <= candidate <= INT8_MAX:
        raise ValueError("state and candidate must fit signed int8")
    if not 0 <= gate_u8 <= U8_MAX:
        raise ValueError("gate_u8 must fit uint8")
    numerator = gate_u8 * candidate + (U8_MAX - gate_u8) * previous
    result = divide_round_half_up_away_from_zero(numerator, U8_MAX)
    return max(INT8_MIN, min(INT8_MAX, result))


def attention_window(
    query: Sequence[int], keys: Sequence[Sequence[int]], values: Sequence[Sequence[int]], *,
    exp_table: Sequence[int] | None = None,
) -> list[int]:
    """One integer attention query over at most 128 signed-int8 key/value rows.

    Dot scores use a fixed divide-by-128 scale and clamp to int8. Softmax uses the
    committed signed-int8 exp table over score deltas; the weighted output rounds
    nearest with ties away from zero.
    """
    q = _int8_array(query, name="query")
    k = _int8_array(keys, name="keys")
    v = _int8_array(values, name="values")
    if q.ndim != 1 or k.ndim != 2 or v.shape != k.shape or k.shape[1] != q.size:
        raise ValueError("query, keys and values have incompatible shapes")
    if not 1 <= k.shape[0] <= 128:
        raise ValueError("attention window must contain 1..128 rows")
    table = list(exp_table if exp_table is not None else build_stage3_activation_tables()["exp_u8"])
    if len(table) != 256:
        raise ValueError("exp_table must contain 256 bytes")
    scores = [max(INT8_MIN, min(INT8_MAX, divide_round_half_up_away_from_zero(int(np.dot(q, row)), 128))) for row in k]
    maximum = max(scores)
    weights = [table[max(INT8_MIN, score - maximum) - INT8_MIN] for score in scores]
    total = sum(weights)
    if total <= 0:
        raise ValueError("attention exponential weights must have positive sum")
    return [
        max(INT8_MIN, min(INT8_MAX, divide_round_half_up_away_from_zero(
            sum(weight * int(v[row, column]) for row, weight in enumerate(weights)), total
        )))
        for column in range(v.shape[1])
    ]


def router_top1(router_scores: Sequence[int]) -> int:
    """Choose the highest score; ties resolve to the lowest expert index."""
    scores = list(router_scores)
    if not scores or any(type(score) is not int for score in scores):
        raise ValueError("router_scores must be a non-empty sequence of integers")
    return max(range(len(scores)), key=lambda index: scores[index])


def top_k_mask(values: Sequence[int], k: int = 32) -> list[int]:
    """Select exactly k signed-int8 values using a 256-bin threshold histogram.

    Equal values at the boundary prefer the lowest original index.
    """
    items = [int(value) for value in values]
    if any(value < INT8_MIN or value > INT8_MAX for value in items):
        raise ValueError("top-k inputs must fit signed int8")
    if not 1 <= k <= len(items):
        raise ValueError("k must be between 1 and the vector length")
    histogram = [0] * 256
    for value in items:
        histogram[value - INT8_MIN] += 1
    above = 0
    threshold_bin = 255
    while threshold_bin >= 0 and above + histogram[threshold_bin] < k:
        above += histogram[threshold_bin]
        threshold_bin -= 1
    threshold = threshold_bin + INT8_MIN
    selected = [index for index, value in enumerate(items) if value > threshold]
    selected.extend(index for index, value in enumerate(items) if value == threshold)
    selected = selected[:k]
    mask = [0] * len(items)
    for index in selected:
        mask[index] = 1
    return mask


def relu_squared_expert(
    inputs: Sequence[int], experts: Sequence[tuple[Sequence[Sequence[int]], Sequence[Sequence[int]]]],
    router_scores: Sequence[int], *, top_k: int = 32,
) -> list[int]:
    """Run the selected integer expert: two matrix projections with a top-k ReLU² mask."""
    x = _int8_array(inputs, name="inputs")
    expert_index = router_top1(router_scores)
    if len(experts) != len(router_scores):
        raise ValueError("one router score is required for each expert")
    w1 = np.asarray(experts[expert_index][0], dtype=np.int32)
    w2 = np.asarray(experts[expert_index][1], dtype=np.int32)
    if w1.ndim != 2 or w1.shape[1] != x.size or w2.ndim != 2 or w2.shape[1] != w1.shape[0]:
        raise ValueError("expert weight shapes are incompatible")
    hidden_acc = w1 @ x.astype(np.int32)
    hidden_q = [max(0, min(U8_MAX, divide_round_half_up_away_from_zero(int(value) ** 2, 64))) for value in hidden_acc]
    hidden = np.asarray(hidden_q, dtype=np.int16)
    selected = top_k_mask(hidden.tolist(), min(top_k, hidden.size))
    hidden = hidden * np.asarray(selected, dtype=np.int16)
    output = w2 @ hidden.astype(np.int32)
    return [max(INT8_MIN, min(INT8_MAX, int(value))) for value in output]


def class_factored_head(class_logits: Sequence[int], token_logits: Sequence[Sequence[int]]) -> list[int]:
    """Combine 32 class scores with 32 within-class token scores into 1024 logits."""
    classes = list(class_logits)
    tokens = np.asarray(token_logits)
    if len(classes) != 32 or tokens.shape != (32, 32):
        raise ValueError("class-factored head requires 32 classes and a 32x32 token head")
    if any(type(value) is not int for value in classes) or not np.issubdtype(tokens.dtype, np.integer):
        raise TypeError("head logits must be integers")
    return [classes[row] + int(tokens[row, column]) for row in range(32) for column in range(32)]


def xorshift32_next(state: int) -> tuple[int, int]:
    """Return the next uint32 and nonzero xorshift32 state."""
    if not 0 <= state <= 0xFFFFFFFF:
        raise ValueError("state must fit uint32")
    value = state or 0x6D2B79F5
    value ^= (value << 13) & 0xFFFFFFFF
    value ^= value >> 17
    value ^= (value << 5) & 0xFFFFFFFF
    value &= 0xFFFFFFFF
    return value, value


def sample_token(logits: Sequence[int], *, seed: int, exp_table: Sequence[int] | None = None) -> tuple[int, int]:
    """Sample from integer logits using the byte exp table and return (index, new_seed)."""
    values = list(logits)
    if not values or any(type(value) is not int for value in values):
        raise ValueError("logits must be a non-empty integer sequence")
    table = list(exp_table if exp_table is not None else build_stage3_activation_tables()["exp_u8"])
    maximum = max(values)
    weights = [table[max(INT8_MIN, max(-128, value - maximum)) - INT8_MIN] for value in values]
    total = sum(weights)
    if total <= 0:
        raise ValueError("sampling weights must have positive sum")
    random_value, next_seed = xorshift32_next(seed)
    choice = random_value % total
    cumulative = 0
    for index, weight in enumerate(weights):
        cumulative += weight
        if choice < cumulative:
            return index, next_seed
    raise AssertionError("unreachable weighted sample")


def copy_or_generate(*, copy_requested: bool, prompt_tokens: Sequence[int], generated_tokens: Sequence[int]) -> tuple[str, list[int]]:
    """Choose copy or generation as a separate runtime action."""
    if copy_requested:
        return "copy", list(prompt_tokens)
    return "generate", list(generated_tokens)
