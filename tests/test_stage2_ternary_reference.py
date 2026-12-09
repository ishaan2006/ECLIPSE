"""P5-T01.2.1: Stage 2 ternary integer forward pass reference (lookup tables versus direct integer products; KV
quantizer; RoPE identity; smoke test of the real IR when build/P5-T01.1 exists)."""

from pathlib import Path

import numpy as np
import pytest

from reference.stage2_ternary_llama_reference import (
    DEFAULT_IR_BLOB,
    DEFAULT_IR_JSON,
    make_ternary_linear_layer,
    quantize_kv_vector_to_int8_with_int32_q16_step,
    rotate_pairs_q16,
    run_ternary_linear_direct_q16,
    run_ternary_linear_with_group_scales_q16,
)

REPOSITORY_ROOT = Path(__file__).resolve().parent.parent


def _random_ternary_layer(generator, output_size, input_size):
    codes = generator.integers(-1, 2, size=(output_size, input_size))
    scales = generator.integers(1, 120, size=(output_size, input_size // 128))
    return make_ternary_linear_layer(codes, scales)


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_lookup_table_linear_equals_direct_integer_products(seed):
    generator = np.random.default_rng(seed)
    layer = _random_ternary_layer(generator, output_size=24, input_size=256)
    input_q16 = generator.integers(-(1 << 18), 1 << 18, size=256)
    assert np.array_equal(run_ternary_linear_with_group_scales_q16(input_q16, layer),
                          run_ternary_linear_direct_q16(input_q16, layer))


def test_lookup_table_linear_with_zero_input_is_zero():
    generator = np.random.default_rng(4)
    layer = _random_ternary_layer(generator, output_size=5, input_size=128)
    assert np.array_equal(run_ternary_linear_with_group_scales_q16(np.zeros(128, dtype=np.int64), layer), np.zeros(5))


def test_make_ternary_linear_layer_rejects_scale_shape_mismatch():
    with pytest.raises(ValueError, match="scales shape"):
        make_ternary_linear_layer(np.zeros((4, 256), dtype=np.int64), np.ones((4, 1), dtype=np.int64))


def test_kv_quantizer_has_no_clipping_and_error_within_half_a_step():
    generator = np.random.default_rng(7)
    vector = generator.integers(-(1 << 20), 1 << 20, size=64)
    codes, step = quantize_kv_vector_to_int8_with_int32_q16_step(vector)
    assert codes.dtype == np.int8 and np.abs(codes.astype(np.int64)).max() <= 127
    assert np.abs(codes.astype(np.int64) * step - vector).max() <= step / 2


def test_kv_quantizer_zero_vector_has_zero_codes_and_unit_step():
    codes, step = quantize_kv_vector_to_int8_with_int32_q16_step(np.zeros(64, dtype=np.int64))
    assert step == 1 and not codes.any()


def test_rope_with_unit_rotation_is_identity():
    vector = np.arange(-32, 32, dtype=np.int64) * 1000
    cos_row = np.full(16, 65536, dtype=np.int64)
    sin_row = np.zeros(16, dtype=np.int64)
    assert np.array_equal(rotate_pairs_q16(vector, cos_row, sin_row, head_size=32), vector)


@pytest.mark.skipif(not (REPOSITORY_ROOT / DEFAULT_IR_JSON).exists(),
                    reason="P5-T01.1 IR not built (run compiler/export_ternary_student_into_eclipse_ir.py)")
def test_real_ir_forward_pass_runs_two_positions_without_overflow():
    from reference.stage2_ternary_llama_reference import load_stage2_integer_llama_from_eclipse_ir

    model = load_stage2_integer_llama_from_eclipse_ir(REPOSITORY_ROOT / DEFAULT_IR_JSON,
                                                      REPOSITORY_ROOT / DEFAULT_IR_BLOB, maximum_positions=4)
    first_logits = model.forward(1, 0)
    second_logits = model.forward(int(np.argmax(first_logits)), 1)
    assert first_logits.shape == (1024,) and first_logits.dtype == np.int64
    assert second_logits.shape == (1024,)
    assert np.abs(second_logits).max() < (1 << 40)


@pytest.mark.skipif(not (REPOSITORY_ROOT / DEFAULT_IR_JSON).exists(),
                    reason="P5-T01.1 IR not built (run compiler/export_ternary_student_into_eclipse_ir.py)")
def test_attention_at_first_position_returns_the_value_vector_exactly():
    from reference.stage2_ternary_llama_reference import load_stage2_integer_llama_from_eclipse_ir

    model = load_stage2_integer_llama_from_eclipse_ir(REPOSITORY_ROOT / DEFAULT_IR_JSON,
                                                      REPOSITORY_ROOT / DEFAULT_IR_BLOB, maximum_positions=2)
    generator = np.random.default_rng(9)
    model.value_codes[0, 0] = generator.integers(-127, 128, size=model.config.kv_dim)
    model.value_steps_q16[0, 0] = 1234
    query_q16 = generator.integers(-(1 << 19), 1 << 19, size=model.config.dim)
    attended = model._attend(0, 0, query_q16)
    head_size, kv_multiplier = model.config.head_size, model.config.n_heads // model.config.n_kv_heads
    expected = np.concatenate([
        model.value_codes[0, 0, (head // kv_multiplier) * head_size:(head // kv_multiplier + 1) * head_size] * 1234
        for head in range(model.config.n_heads)])
    assert np.array_equal(attended, expected)
