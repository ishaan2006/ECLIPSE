"""Stage 2 student integer forward pass (P5-T01.2.1). Host oracle: its outputs become the golden vectors (P5-T01.2.2).

Same operation order as reference/integer_llama_reference.py, with three changes for the ternary student:
- every linear layer is a ternary dense layer: codes in {-1, 0, +1} with one Q8.8 scale per group of 128 inputs,
  evaluated with subset-sum lookup tables over groups of 4 inputs (additions and table reads only);
- the KV cache holds int8 codes per vector with one int32 Q16 step per (layer, position, K or V);
- embeddings and RMSNorm weights are the IR's integer forms (reference/stage2_integer_forms.py).
Everything is loaded from the IR files, validated by reference/validate_eclipse_ir.py. No float in the forward pass.
"""

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from reference.integer_llama_reference import (
    Q16_ONE,
    IntegerOverflowError,
    build_exponent_table_q16,
    build_rope_tables_q16,
    build_sigmoid_table_q16,
    check_fits_in_int32,
    matmul_int8_q16,
    rmsnorm_q16,
    silu_q16,
    softmax_q16,
)
from reference.ternary_lut_subset_sum_reference import (
    build_subset_sum_tables,
    encode_ternary_codes_as_plus_and_minus_masks,
)
from reference.ternary_packing import unpack_two_bit_slots_into_ternary_codes
from reference.validate_eclipse_ir import load_validated_eclipse_ir, read_tensor_as_numpy

LUT_GROUP_SIZE_INPUTS = 4
SCALE_GROUP_SIZE_INPUTS = 128
LUT_GROUPS_PER_SCALE_BLOCK = SCALE_GROUP_SIZE_INPUTS // LUT_GROUP_SIZE_INPUTS
KV_CODE_MAXIMUM = 127
INT32_MAXIMUM = (1 << 31) - 1
ACCUMULATOR_OVERFLOW_BOUND = 1 << 60
SIXTEEN_BIT_ROUNDING = 1 << 15
THIRTY_TWO_BIT_ROUNDING = 1 << 31
TERNARY_LINEAR_NAMES = ("wq", "wk", "wv", "wo", "w1", "w2", "w3")
STAGE2_MODEL_ARGUMENTS = {"dim": 256, "n_layers": 6, "n_heads": 8, "n_kv_heads": 2, "hidden_dim": 640,
                          "vocab_size": 1024}
BEGINNING_OF_SEQUENCE_TOKEN_ID = 1
DEFAULT_IR_JSON = Path("build/P5-T01.1/stage2_ternary_g128_student.eclipse.json")
DEFAULT_IR_BLOB = Path("build/P5-T01.1/stage2_ternary_g128_student.eclipse.bin")


@dataclass(frozen=True)
class Stage2Config:
    dim: int
    n_layers: int
    n_heads: int
    n_kv_heads: int
    hidden_dim: int
    vocab_size: int

    @property
    def head_size(self) -> int:
        return self.dim // self.n_heads

    @property
    def kv_dim(self) -> int:
        return self.n_kv_heads * self.head_size


@dataclass(frozen=True)
class TernaryLinearLayer:
    codes_out_by_in: np.ndarray  # int64 in {-1, 0, +1}; kept for the direct oracle only
    plus_masks: np.ndarray  # uint8 [outputs, inputs / 4]
    minus_masks: np.ndarray  # uint8 [outputs, inputs / 4]
    scales_q88: np.ndarray  # int64 [outputs, inputs / 128]


def make_ternary_linear_layer(codes_out_by_in: np.ndarray, scales_q88: np.ndarray) -> TernaryLinearLayer:
    output_size, input_size = codes_out_by_in.shape
    if input_size % SCALE_GROUP_SIZE_INPUTS:
        raise ValueError(f"input size {input_size} is not a multiple of the scale group {SCALE_GROUP_SIZE_INPUTS}")
    if scales_q88.shape != (output_size, input_size // SCALE_GROUP_SIZE_INPUTS):
        raise ValueError(f"scales shape {scales_q88.shape} does not match a {output_size} x {input_size} layer")
    plus_masks, minus_masks = encode_ternary_codes_as_plus_and_minus_masks(codes_out_by_in, LUT_GROUP_SIZE_INPUTS)
    return TernaryLinearLayer(codes_out_by_in.astype(np.int64), plus_masks, minus_masks, scales_q88.astype(np.int64))


def quantize_input_vector_to_int8_q16(input_q16: np.ndarray) -> tuple[np.ndarray, int]:
    """Returns (int8-range values as int64, real value of one step in Q16).
    DUPLICATE_OF: reference/integer_llama_reference.py:matmul_int8_q16 (same rule, returned instead of multiplied)."""
    input_maximum = int(np.max(np.abs(input_q16)))
    if input_maximum == 0:
        return np.zeros(input_q16.shape, dtype=np.int64), 1
    absolute = np.abs(input_q16)
    quantized = np.sign(input_q16) * ((absolute * 127 * 2 + input_maximum) // (2 * input_maximum))
    activation_scale_q16 = max((input_maximum + 63) // 127, 1)
    return quantized.astype(np.int64), activation_scale_q16


def run_ternary_linear_with_group_scales_q16(input_q16: np.ndarray, layer: TernaryLinearLayer) -> np.ndarray:
    """Output Q16 = round((sum over 128-input blocks of scale_q88 * block_sum) * activation_scale_q16 / 256).
    Block sums come from table lookups only: one subset-sum table per group of 4 inputs, shared by all outputs."""
    input_int8, activation_scale_q16 = quantize_input_vector_to_int8_q16(input_q16)
    tables = build_subset_sum_tables(input_int8, LUT_GROUP_SIZE_INPUTS)
    group_indices = np.arange(tables.shape[0])[None, :]
    per_group_sums = (tables[group_indices, layer.plus_masks.astype(np.int64)]
                      - tables[group_indices, layer.minus_masks.astype(np.int64)])
    block_sums = per_group_sums.reshape(per_group_sums.shape[0], -1, LUT_GROUPS_PER_SCALE_BLOCK).sum(axis=2)
    scaled_accumulator = (block_sums * layer.scales_q88).sum(axis=1)
    return (scaled_accumulator * activation_scale_q16 + 128) >> 8


def run_ternary_linear_direct_q16(input_q16: np.ndarray, layer: TernaryLinearLayer) -> np.ndarray:
    """Same result computed by plain integer multiplies. Used only to check the lookup-table version."""
    input_int8, activation_scale_q16 = quantize_input_vector_to_int8_q16(input_q16)
    output_size = layer.codes_out_by_in.shape[0]
    products = layer.codes_out_by_in.reshape(output_size, -1, SCALE_GROUP_SIZE_INPUTS) * input_int8.reshape(
        -1, SCALE_GROUP_SIZE_INPUTS)[None]
    block_sums = products.sum(axis=2)
    scaled_accumulator = (block_sums * layer.scales_q88).sum(axis=1)
    return (scaled_accumulator * activation_scale_q16 + 128) >> 8


def quantize_kv_vector_to_int8_with_int32_q16_step(vector_q16: np.ndarray) -> tuple[np.ndarray, int]:
    """Returns (int8 codes, step in Q16 units). step = ceil(max |v| / 127), so no code is clipped; FAIL_FAST on overflow."""
    maximum_absolute = int(np.max(np.abs(vector_q16)))
    step_q16 = max(-(-maximum_absolute // KV_CODE_MAXIMUM), 1)
    if step_q16 > INT32_MAXIMUM:
        raise IntegerOverflowError("KV step exceeds int32")
    absolute = np.abs(vector_q16)
    codes = np.sign(vector_q16) * ((absolute * 2 + step_q16) // (2 * step_q16))  # round half away from zero
    if np.max(np.abs(codes)) > KV_CODE_MAXIMUM:
        raise IntegerOverflowError("KV code exceeds 127")
    return codes.astype(np.int8), step_q16


def rotate_pairs_q16(vector_q16: np.ndarray, cos_row_q16: np.ndarray, sin_row_q16: np.ndarray,
                     head_size: int) -> np.ndarray:
    """DUPLICATE_OF: reference/integer_llama_reference.py:QuantizedLlama._rotate_pairs (same arithmetic)."""
    pair_count = vector_q16.size // 2
    pair_head_index = np.arange(pair_count) % (head_size // 2)
    even, odd = vector_q16[0::2], vector_q16[1::2]
    cos_values, sin_values = cos_row_q16[pair_head_index], sin_row_q16[pair_head_index]
    rotated = np.empty_like(vector_q16)
    rotated[0::2] = (even * cos_values - odd * sin_values + SIXTEEN_BIT_ROUNDING) >> 16
    rotated[1::2] = (even * sin_values + odd * cos_values + SIXTEEN_BIT_ROUNDING) >> 16
    return rotated


INT8_ROW_SCALE_FRACTION_BITS = 24
INT8_CODE_MAXIMUM = 127
INT8_ROW_SCALE_ROUNDING = 1 << (INT8_ROW_SCALE_FRACTION_BITS - 1)
PRODUCT_BOUND_INT8_ROW_SCALE = 1 << 62


@dataclass(frozen=True)
class Int8RowScaleLinearLayer:
    """INT8 kernel format (I8ROWS): one int8 code per weight, one Q24 scale per output row."""
    codes_out_by_in: np.ndarray  # int64 in [-127, 127]
    row_scale_q24: np.ndarray  # int64 [outputs], >= 1
    row_code_sum: np.ndarray  # int64 [outputs]


def requantize_ternary_layer_to_int8_rows(layer: TernaryLinearLayer) -> Int8RowScaleLinearLayer:
    """Integer-only requantization of the dequantized ternary weights (codes times Q8.8 group scales, units of 2^-8).
    row_scale_q24 = round(max|row| / 127 * 2^24 / 256) and code = round(weight / row_scale), both round half up."""
    weights_units_q8 = layer.codes_out_by_in * np.repeat(layer.scales_q88, SCALE_GROUP_SIZE_INPUTS, axis=1)
    row_maximum_units_q8 = np.max(np.abs(weights_units_q8), axis=1)
    if np.any(row_maximum_units_q8 == 0):
        raise ValueError("a weight row is all zeros; its INT8 row scale would be undefined")
    # row_scale_q24 = row_max_q8 / 256 / 127 * 2^24 = row_max_q8 * 2^16 / 127
    row_scale_numerator = row_maximum_units_q8 * (1 << (INT8_ROW_SCALE_FRACTION_BITS - 8))
    row_scale_q24 = (2 * row_scale_numerator + INT8_CODE_MAXIMUM) // (2 * INT8_CODE_MAXIMUM)
    # code = weight / (row_scale_q24 / 2^24) = weight_units_q8 * 2^16 / row_scale_q24
    scaled_units = weights_units_q8 * (1 << (INT8_ROW_SCALE_FRACTION_BITS - 8))
    divisor = row_scale_q24[:, None]
    magnitude_codes = (2 * np.abs(scaled_units) + divisor) // (2 * divisor)
    codes = np.sign(scaled_units) * magnitude_codes
    if np.any(np.abs(codes) > INT8_CODE_MAXIMUM):
        raise ValueError(f"requantized INT8 code exceeds {INT8_CODE_MAXIMUM}: the row scale rounding is wrong")
    return Int8RowScaleLinearLayer(codes.astype(np.int64), row_scale_q24.astype(np.int64),
                                   codes.sum(axis=1).astype(np.int64))


def run_int8_row_scale_linear_q16(input_q16: np.ndarray, layer: Int8RowScaleLinearLayer) -> np.ndarray:
    """I8ROWS arithmetic: output Q16 = (sum(code * input_code) * row_scale_q24 * activation_scale_q16 + 2^23) >> 24.
    The calculator computes the same sum with the zero-point trick (code + 128); the result is identical."""
    input_int8, activation_scale_q16 = quantize_input_vector_to_int8_q16(input_q16)
    accumulators = layer.codes_out_by_in @ input_int8
    if np.max(np.abs(accumulators)) >= (1 << 24):
        raise IntegerOverflowError("INT8 accumulator exceeds 24 bits (the calculator's MLT chunk bound)")
    product_bound = np.max(np.abs(accumulators)) * int(np.max(layer.row_scale_q24)) * activation_scale_q16
    if product_bound >= PRODUCT_BOUND_INT8_ROW_SCALE:
        raise IntegerOverflowError("INT8 requantization product exceeds 62 bits")
    scaled = accumulators * layer.row_scale_q24 * activation_scale_q16
    return (scaled + INT8_ROW_SCALE_ROUNDING) >> INT8_ROW_SCALE_FRACTION_BITS


class Stage2IntegerLlama:
    def __init__(self, config: Stage2Config, embedding_codes_int8: np.ndarray, embedding_row_scale_q16: np.ndarray,
                 attention_norm_q12: list, ffn_norm_q12: list, final_norm_q12: np.ndarray,
                 layers: list[dict[str, TernaryLinearLayer]], maximum_positions: int,
                 int8_row_scale_layers_by_layer_index_and_slot: dict | None = None):
        self.int8_row_scale_layers = dict(int8_row_scale_layers_by_layer_index_and_slot or {})
        self.config = config
        self.maximum_positions = maximum_positions
        self.embedding_codes_int8 = embedding_codes_int8
        self.embedding_row_scale_q16 = embedding_row_scale_q16
        self.attention_norm_q12 = attention_norm_q12
        self.ffn_norm_q12 = ffn_norm_q12
        self.final_norm_q12 = final_norm_q12
        self.layers = layers
        self.exponent_table = build_exponent_table_q16()
        self.sigmoid_table = build_sigmoid_table_q16()
        self.rope_cos_q16, self.rope_sin_q16 = build_rope_tables_q16(config, maximum_positions)
        self.reciprocal_sqrt_head_size_q16 = round(Q16_ONE / np.sqrt(config.head_size))
        self.key_codes = np.zeros((config.n_layers, maximum_positions, config.kv_dim), dtype=np.int64)
        self.key_steps_q16 = np.zeros((config.n_layers, maximum_positions), dtype=np.int64)
        self.value_codes = np.zeros_like(self.key_codes)
        self.value_steps_q16 = np.zeros_like(self.key_steps_q16)

    def _linear_q16(self, layer_index: int, slot_name: str, input_q16: np.ndarray) -> np.ndarray:
        """A matrix runs the INT8 row-scale kernel when it is in the mix, otherwise the ternary LUT kernel."""
        int8_layer = self.int8_row_scale_layers.get((layer_index, slot_name))
        if int8_layer is not None:
            return run_int8_row_scale_linear_q16(input_q16, int8_layer)
        return run_ternary_linear_with_group_scales_q16(input_q16, self.layers[layer_index][slot_name])

    def _attend(self, layer: int, position: int, q_q16: np.ndarray) -> np.ndarray:
        c = self.config
        kv_multiplier = c.n_heads // c.n_kv_heads
        attended = np.zeros(c.dim, dtype=np.int64)
        key_steps = self.key_steps_q16[layer, :position + 1]
        value_steps = self.value_steps_q16[layer, :position + 1]
        for head in range(c.n_heads):
            kv_head = head // kv_multiplier
            kv_slice = slice(kv_head * c.head_size, (kv_head + 1) * c.head_size)
            query_head = q_q16[head * c.head_size:(head + 1) * c.head_size]
            key_codes = self.key_codes[layer, :position + 1, kv_slice]
            value_codes = self.value_codes[layer, :position + 1, kv_slice]
            dots_q32 = (key_codes @ query_head) * key_steps
            if np.max(np.abs(dots_q32)) > ACCUMULATOR_OVERFLOW_BOUND:
                raise IntegerOverflowError(f"attention dot product exceeds the bound in layer {layer}")
            scores_q16 = (dots_q32 * self.reciprocal_sqrt_head_size_q16 + THIRTY_TWO_BIT_ROUNDING) >> 32
            weights_q16 = softmax_q16(scores_q16, self.exponent_table)
            # weight (Q16) * code * step (Q16 units) is Q32; the output is Q16, so the shift is 16.
            coefficients_q32 = weights_q16 * value_steps
            attended_q32 = value_codes.T @ coefficients_q32
            attended[head * c.head_size:(head + 1) * c.head_size] = (attended_q32 + SIXTEEN_BIT_ROUNDING) >> 16
        return attended

    def forward(self, token: int, position: int) -> np.ndarray:
        """Logits in Q16 (int64, shape [vocab_size]). Writes this position into the KV cache."""
        c = self.config
        if not 0 <= position < self.maximum_positions:
            raise ValueError(f"position {position} outside 0..{self.maximum_positions - 1}")
        if not 0 <= token < c.vocab_size:
            raise ValueError(f"token {token} outside 0..{c.vocab_size - 1}")
        x = self.embedding_codes_int8[token].astype(np.int64) * self.embedding_row_scale_q16[token].astype(np.int64)
        cos_row, sin_row = self.rope_cos_q16[position], self.rope_sin_q16[position]
        for layer_index in range(c.n_layers):
            normed = rmsnorm_q16(x, self.attention_norm_q12[layer_index])
            q = self._linear_q16(layer_index, "wq", normed)
            k = self._linear_q16(layer_index, "wk", normed)
            v = self._linear_q16(layer_index, "wv", normed)
            q = rotate_pairs_q16(q, cos_row, sin_row, c.head_size)
            k = rotate_pairs_q16(k, cos_row, sin_row, c.head_size)
            self.key_codes[layer_index, position], self.key_steps_q16[layer_index, position] = (
                quantize_kv_vector_to_int8_with_int32_q16_step(k))
            self.value_codes[layer_index, position], self.value_steps_q16[layer_index, position] = (
                quantize_kv_vector_to_int8_with_int32_q16_step(v))
            attended = self._attend(layer_index, position, q)
            x = x + self._linear_q16(layer_index, "wo", attended)
            check_fits_in_int32(x, f"attention residual layer {layer_index}")
            normed = rmsnorm_q16(x, self.ffn_norm_q12[layer_index])
            gate = self._linear_q16(layer_index, "w1", normed)
            up = self._linear_q16(layer_index, "w3", normed)
            hidden = (silu_q16(gate, self.sigmoid_table) * up) >> 16
            x = x + self._linear_q16(layer_index, "w2", hidden)
            check_fits_in_int32(x, f"ffn residual layer {layer_index}")
        x = rmsnorm_q16(x, self.final_norm_q12)
        return matmul_int8_q16(self.embedding_codes_int8, self.embedding_row_scale_q16.astype(np.int64), x)


def load_stage2_integer_llama_from_eclipse_ir(ir_json_path: Path, ir_blob_path: Path,
                                              maximum_positions: int = 128) -> Stage2IntegerLlama:
    """Loads the student from the IR only. FAIL_FAST if the IR shapes disagree with STAGE2_MODEL_ARGUMENTS."""
    metadata, blob = load_validated_eclipse_ir(ir_json_path, ir_blob_path)
    config = Stage2Config(**STAGE2_MODEL_ARGUMENTS)
    tensors = {tensor["tensor_name"]: tensor for tensor in metadata["tensors"]}
    layers_by_name = {layer["layer_name"]: layer for layer in metadata["layers"]}
    if len(layers_by_name) != config.n_layers * len(TERNARY_LINEAR_NAMES):
        raise ValueError(f"IR has {len(layers_by_name)} ternary layers, expected {config.n_layers * 7}")

    embedding_codes = read_tensor_as_numpy(blob, tensors["tok_embeddings_int8"]).astype(np.int8)
    if embedding_codes.shape != (config.vocab_size, config.dim):
        raise ValueError(f"embedding shape {embedding_codes.shape} != {(config.vocab_size, config.dim)}")
    embedding_row_scale_q16 = read_tensor_as_numpy(blob, tensors["tok_embeddings_row_scale_q16"]).astype(np.int64)

    layers = []
    attention_norms, ffn_norms = [], []
    for layer_index in range(config.n_layers):
        layer_matrices = {}
        for name in TERNARY_LINEAR_NAMES:
            layer_matrices[name] = _load_ternary_linear(blob, layers_by_name[f"layer{layer_index}.{name}"])
        expected_shapes = {"wq": (config.dim, config.dim), "wk": (config.kv_dim, config.dim),
                           "wv": (config.kv_dim, config.dim), "wo": (config.dim, config.dim),
                           "w1": (config.hidden_dim, config.dim), "w3": (config.hidden_dim, config.dim),
                           "w2": (config.dim, config.hidden_dim)}
        for name, expected_shape in expected_shapes.items():
            if layer_matrices[name].codes_out_by_in.shape != expected_shape:
                raise ValueError(f"layer{layer_index}.{name} shape {layer_matrices[name].codes_out_by_in.shape} "
                                 f"!= {expected_shape}")
        layers.append(layer_matrices)
        attention_norms.append(read_tensor_as_numpy(blob, tensors[f"layer{layer_index}.attention_norm_q12"]).astype(np.int64))
        ffn_norms.append(read_tensor_as_numpy(blob, tensors[f"layer{layer_index}.ffn_norm_q12"]).astype(np.int64))
    final_norm = read_tensor_as_numpy(blob, tensors["norm_q12"]).astype(np.int64)
    return Stage2IntegerLlama(config, embedding_codes, embedding_row_scale_q16, attention_norms, ffn_norms, final_norm,
                              layers, maximum_positions)


def load_stage2_mixed_integer_llama_from_eclipse_ir(ir_json_path: Path, ir_blob_path: Path,
                                                    int8_matrix_names: list[str],
                                                    maximum_positions: int = 128) -> Stage2IntegerLlama:
    """P4-T11.4.1: the ternary student with the named matrices run as INT8 row-scale matrices.
    Names use the E024 form 'layer<index>_<slot>', for example 'layer0_w1'. FAIL_FAST on unknown or repeated names."""
    model = load_stage2_integer_llama_from_eclipse_ir(ir_json_path, ir_blob_path, maximum_positions)
    for name in int8_matrix_names:
        match = re.fullmatch(r"layer(\d+)_(\w+)", name)
        if match is None or match.group(2) not in TERNARY_LINEAR_NAMES:
            raise ValueError(f"bad matrix name {name!r}; expected layer<index>_<one of {TERNARY_LINEAR_NAMES}>")
        layer_index, slot_name = int(match.group(1)), match.group(2)
        if layer_index >= model.config.n_layers:
            raise ValueError(f"matrix {name!r} is outside the {model.config.n_layers} layers")
        if (layer_index, slot_name) in model.int8_row_scale_layers:
            raise ValueError(f"matrix {name!r} is listed twice")
        model.int8_row_scale_layers[(layer_index, slot_name)] = requantize_ternary_layer_to_int8_rows(
            model.layers[layer_index][slot_name])
    return model


def _load_ternary_linear(blob: bytes, layer: dict) -> TernaryLinearLayer:
    tensors = {tensor["tensor_name"]: tensor for tensor in layer["tensors"]}
    output_size, input_size = layer["output_shape"][0], layer["input_shape"][0]
    packed = read_tensor_as_numpy(blob, tensors["weights"])
    codes = unpack_two_bit_slots_into_ternary_codes(packed, output_size * input_size).reshape(output_size, input_size)
    scales = read_tensor_as_numpy(blob, tensors["scales"]).astype(np.int64)
    return make_ternary_linear_layer(codes.astype(np.int64), scales)
