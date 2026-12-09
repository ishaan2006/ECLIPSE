"""Integer-only transformer reference for stories260K. Its outputs become the golden vectors.

Fixed point: residual stream and all activations are Q16 (value * 65536) unless noted.
Weights are int8 with one Q16 scale per output row. KV cache is int16 Q8.
Every operation uses only integer arithmetic (tables are built from floats once, at load time).
"""
import math

import numpy as np

Q16_ONE = 1 << 16
RMSNORM_WEIGHT_FRACTIONAL_BITS = 12
EXPONENT_TABLE_SIZE = 1024
EXPONENT_TABLE_MINIMUM_INPUT = -16
SIGMOID_TABLE_SIZE = 1024
SIGMOID_TABLE_HALF_RANGE = 8
INT32_MAXIMUM = (1 << 31) - 1


class IntegerOverflowError(ArithmeticError):
    pass


def check_fits_in_int32(values, where):
    if np.max(np.abs(values)) > INT32_MAXIMUM:
        raise IntegerOverflowError(f"value exceeds int32 in {where}")


def quantize_matrix_per_output_row(float_matrix):
    """Return (int8 matrix, uint32 Q16 scale per row). Symmetric, round to nearest."""
    row_maximum = np.max(np.abs(float_matrix), axis=1)
    row_scale_real = np.where(row_maximum > 0, row_maximum / 127.0, 1.0)
    quantized = np.clip(np.rint(float_matrix / row_scale_real[:, None]), -127, 127).astype(np.int8)
    scale_q16 = np.rint(row_scale_real * Q16_ONE).astype(np.int64)
    return quantized, scale_q16


def build_exponent_table_q16():
    inputs = EXPONENT_TABLE_MINIMUM_INPUT * (1 - np.arange(EXPONENT_TABLE_SIZE) / (EXPONENT_TABLE_SIZE - 1))
    return np.rint(np.exp(inputs) * Q16_ONE).astype(np.int64)  # index 0 is exp(-16), last is exp(0)


def build_sigmoid_table_q16():
    inputs = -SIGMOID_TABLE_HALF_RANGE + 2 * SIGMOID_TABLE_HALF_RANGE * np.arange(SIGMOID_TABLE_SIZE) / (SIGMOID_TABLE_SIZE - 1)
    return np.rint(Q16_ONE / (1 + np.exp(-inputs))).astype(np.int64)


def build_rope_tables_q16(config, position_count):
    pair_head_dims = np.arange(0, config.dim, 2)[: config.head_size // 2] % config.head_size
    frequencies = 1.0 / np.power(10000.0, pair_head_dims / config.head_size)
    angles = np.arange(position_count)[:, None] * frequencies[None, :]
    return np.rint(np.cos(angles) * Q16_ONE).astype(np.int64), np.rint(np.sin(angles) * Q16_ONE).astype(np.int64)


def rmsnorm_q16(x_q16, weight_q12):
    sum_of_squares = int(np.sum(x_q16.astype(np.int64) ** 2))
    mean_square_q32 = sum_of_squares // x_q16.size + 42950  # 1e-5 in Q32
    root_mean_square_q16 = max(math.isqrt(mean_square_q32), 1)
    inverse_q16 = (1 << 32) // root_mean_square_q16
    normalized_q16 = (x_q16.astype(np.int64) * inverse_q16) >> 16
    return (normalized_q16 * weight_q12) >> RMSNORM_WEIGHT_FRACTIONAL_BITS


def matmul_int8_q16(weights_int8, row_scale_q16, input_q16):
    """out[i] = sum_j W[i,j]*x[j] in Q16, using dynamic int8 quantization of the input vector."""
    input_maximum = int(np.max(np.abs(input_q16)))
    if input_maximum == 0:
        return np.zeros(weights_int8.shape[0], dtype=np.int64)
    activation_scale_q16 = max((input_maximum + 63) // 127, 1)  # real value of one int8 step, in Q16
    absolute = np.abs(input_q16)
    quantized_input = (np.sign(input_q16) * ((absolute * 127 * 2 + input_maximum) // (2 * input_maximum))).astype(np.int64)
    accumulator = weights_int8.astype(np.int64) @ quantized_input
    return (accumulator * activation_scale_q16 * row_scale_q16 + (1 << 15)) >> 16


def softmax_q16(scores_q16, exponent_table):
    deltas = scores_q16 - np.max(scores_q16)  # <= 0
    index = ((-deltas) * (EXPONENT_TABLE_SIZE - 1) + (EXPONENT_TABLE_MINIMUM_INPUT * -Q16_ONE // 2)) // (
        -EXPONENT_TABLE_MINIMUM_INPUT * Q16_ONE)
    table_index = (EXPONENT_TABLE_SIZE - 1) - np.minimum(index, EXPONENT_TABLE_SIZE - 1)
    exponentials = exponent_table[table_index]
    exponentials = np.where(index >= EXPONENT_TABLE_SIZE, 0, exponentials)
    total = int(np.sum(exponentials))
    return (exponentials << 16) // total


def silu_q16(x_q16, sigmoid_table):
    half_range_q16 = SIGMOID_TABLE_HALF_RANGE * Q16_ONE
    index = ((x_q16 + half_range_q16) * (SIGMOID_TABLE_SIZE - 1) + half_range_q16) // (2 * half_range_q16)
    sigmoid_q16 = sigmoid_table[np.clip(index, 0, SIGMOID_TABLE_SIZE - 1)]
    return (x_q16 * sigmoid_q16) >> 16


class QuantizedLlama:
    def __init__(self, config, float_tensors, maximum_positions=128):
        self.config = config
        self.maximum_positions = maximum_positions
        self.matrices = {}
        for name in ("wq", "wk", "wv", "wo", "w1", "w2", "w3"):
            self.matrices[name] = [quantize_matrix_per_output_row(float_tensors[name][layer]) for layer in range(config.n_layers)]
        self.embedding = quantize_matrix_per_output_row(float_tensors["token_embedding_table"])  # also the classifier
        for name in ("rms_att_weight", "rms_ffn_weight"):
            self.matrices[name] = [self._to_q12(float_tensors[name][layer]) for layer in range(config.n_layers)]
        self.rms_final_q12 = self._to_q12(float_tensors["rms_final_weight"])
        self.exponent_table = build_exponent_table_q16()
        self.sigmoid_table = build_sigmoid_table_q16()
        self.rope_cos_q16, self.rope_sin_q16 = build_rope_tables_q16(config, maximum_positions)
        self.reciprocal_sqrt_head_size_q16 = round(Q16_ONE / math.sqrt(config.head_size))
        self.key_cache_q8 = np.zeros((config.n_layers, maximum_positions, config.kv_dim), dtype=np.int64)
        self.value_cache_q8 = np.zeros_like(self.key_cache_q8)
        self.saturated_kv_cache_writes = 0

    @staticmethod
    def _to_q12(float_weights):
        scaled = np.rint(float_weights * 4096)
        if np.max(np.abs(scaled)) >= 32768:
            raise IntegerOverflowError("rmsnorm weight does not fit int16 Q12")
        return scaled.astype(np.int64)

    def _store_kv(self, cache, layer, position, vector_q16):
        q8 = (vector_q16 + 128) >> 8
        clipped = np.clip(q8, -32768, 32767)
        self.saturated_kv_cache_writes += int(np.sum(clipped != q8))
        cache[layer, position] = clipped

    def _rotate_pairs(self, vector_q16, position):
        cos_row, sin_row = self.rope_cos_q16[position], self.rope_sin_q16[position]
        pair_count = vector_q16.size // 2
        pair_head_index = np.arange(pair_count) % (self.config.head_size // 2)
        even, odd = vector_q16[0::2], vector_q16[1::2]
        cos_values, sin_values = cos_row[pair_head_index], sin_row[pair_head_index]
        rotated = np.empty_like(vector_q16)
        rotated[0::2] = (even * cos_values - odd * sin_values + (1 << 15)) >> 16
        rotated[1::2] = (even * sin_values + odd * cos_values + (1 << 15)) >> 16
        return rotated

    def forward(self, token, position):
        c = self.config
        if position >= self.maximum_positions:
            raise ValueError("position exceeds the configured maximum")
        embedding_int8, embedding_scale = self.embedding
        x = embedding_int8[token].astype(np.int64) * embedding_scale[token]  # Q16
        kv_multiplier = c.n_heads // c.n_kv_heads
        for layer in range(c.n_layers):
            normed = rmsnorm_q16(x, self.matrices["rms_att_weight"][layer])
            q = matmul_int8_q16(*self.matrices["wq"][layer], normed)
            k = matmul_int8_q16(*self.matrices["wk"][layer], normed)
            v = matmul_int8_q16(*self.matrices["wv"][layer], normed)
            q, k = self._rotate_pairs(q, position), self._rotate_pairs(k, position)
            self._store_kv(self.key_cache_q8, layer, position, k)
            self._store_kv(self.value_cache_q8, layer, position, v)
            attended = np.zeros(c.dim, dtype=np.int64)
            for head in range(c.n_heads):
                kv_slice = slice((head // kv_multiplier) * c.head_size, (head // kv_multiplier + 1) * c.head_size)
                q_head = q[head * c.head_size:(head + 1) * c.head_size]
                keys = self.key_cache_q8[layer, :position + 1, kv_slice]
                values = self.value_cache_q8[layer, :position + 1, kv_slice]
                dots_q24 = keys @ q_head
                scores_q16 = (dots_q24 * self.reciprocal_sqrt_head_size_q16 + (1 << 23)) >> 24
                weights_q16 = softmax_q16(scores_q16, self.exponent_table)
                attended[head * c.head_size:(head + 1) * c.head_size] = (weights_q16 @ values + 128) >> 8
            x = x + matmul_int8_q16(*self.matrices["wo"][layer], attended)
            check_fits_in_int32(x, f"attention residual layer {layer}")
            normed = rmsnorm_q16(x, self.matrices["rms_ffn_weight"][layer])
            gate = matmul_int8_q16(*self.matrices["w1"][layer], normed)
            up = matmul_int8_q16(*self.matrices["w3"][layer], normed)
            hidden = (silu_q16(gate, self.sigmoid_table) * up) >> 16
            x = x + matmul_int8_q16(*self.matrices["w2"][layer], hidden)
            check_fits_in_int32(x, f"ffn residual layer {layer}")
        x = rmsnorm_q16(x, self.rms_final_q12)
        return matmul_int8_q16(embedding_int8, embedding_scale, x)  # logits, Q16


def generate_greedy_token_ids_integer(config, float_tensors, number_of_tokens, beginning_of_sequence_id=1):
    model, token, produced = QuantizedLlama(config, float_tensors), beginning_of_sequence_id, []
    for position in range(number_of_tokens):
        token = int(np.argmax(model.forward(token, position)))  # np.argmax returns the first maximum
        produced.append(token)
    return produced, model
