"""[host-int] Small independently computed cases for the Stage 3 integer oracle."""
import numpy as np
import pytest

from reference.stage3_integer_student_reference import (
    Stage3StudentIntegerState,
    _expert_layer,
    argmax_first_maximum_wins,
    generate_greedy_tokens,
    int8_matrix_vector_product,
    quantize_vector_to_int8_with_dynamic_shift,
    rms_normalize_to_residual_format,
    round_shift_right_array,
)


def test_signed_shift_matches_section_9_5_positive_bias():
    assert round_shift_right_array(np.array([-5, -3, -1, 1, 3, 5]), 1).tolist() == [-2, -1, 0, 1, 2, 3]


def test_dynamic_shift_and_accumulator_bounds():
    values, shift = quantize_vector_to_int8_with_dynamic_shift(np.array([-256, 254, 0]))
    assert shift == 2
    assert values.tolist() == [-64, 64, 0]
    assert int8_matrix_vector_product(np.array([[127, -127]]), np.array([127, -127])).tolist() == [32258]
    with pytest.raises(ValueError, match='range'):
        int8_matrix_vector_product(np.array([[128]]), np.array([1]))


def test_rms_and_lowest_index_ties():
    assert rms_normalize_to_residual_format(np.full(256, -256), np.full(256, 256)).tolist() == [-256] * 256
    assert argmax_first_maximum_wins(np.array([3, 7, 7])) == 1
    with pytest.raises(ValueError):
        rms_normalize_to_residual_format(np.zeros(256, dtype=np.int64), np.ones(256, dtype=np.int64))


def test_expert_selects_top32_before_byte_saturation():
    # All activations saturate to 255, but only the final 32 are largest BEFORE saturation.
    up = np.zeros((1, 256, 256), dtype=np.int64)
    up[0, :, 0] = 2
    up[0, -32:, 0] = 3
    down = np.zeros((1, 256, 256), dtype=np.int64)
    down[0, 0, -32:] = 1
    weights = {'layer_0_router_codes_int8': np.zeros((1, 256), dtype=np.int64),
               'layer_0_up_codes_int8': up, 'layer_0_down_codes_int8': down,
               'layer_0_up_shift': [0], 'layer_0_down_shift': [0]}
    residual = np.zeros(256, dtype=np.int64)
    residual[0] = 256
    result, expert = _expert_layer(weights, 0, residual)
    assert expert == 0
    assert result[0] == 256 + 32 * 255 * 4


def test_generation_rejects_negative_count_and_state_is_independent():
    with pytest.raises(ValueError):
        generate_greedy_tokens({}, [1], -1)
    a, b = Stage3StudentIntegerState(), Stage3StudentIntegerState()
    a.token_presence[1] = True
    assert not b.token_presence.any()


def test_full_forward_state_attention_copy_and_context_limit():
    from reference.stage3_integer_student_reference import (
        build_stage3_student_lookup_tables,
        consume_token_and_compute_logits,
    )
    weights = {'layer_types': ['mingru', 'attn'], 'tables': build_stage3_student_lookup_tables(),
               'embedding_int8': np.ones((1024, 256), dtype=np.int64),
               'final_norm_weight_q8': np.full(256, 256, dtype=np.int64)}
    for layer, names in ((0, ('gate', 'candidate')), (1, ('query', 'key', 'value', 'output'))):
        for name in names:
            shape = (256, 64) if name == 'output' else ((64, 256) if layer == 1 else (256, 256))
            weights[f'layer_{layer}_{name}_codes_int8'] = np.zeros(shape, dtype=np.int64)
            weights[f'layer_{layer}_{name}_shift'] = 0
        for name, shape in (('router', (1, 256)), ('up', (1, 256, 256)), ('down', (1, 256, 256))):
            weights[f'layer_{layer}_{name}_codes_int8'] = np.zeros(shape, dtype=np.int64)
            weights[f'layer_{layer}_{name}_shift'] = 0 if name == 'router' else [0]
    for name, rows in (('class_head', 32), ('token_head', 1024), ('copy_gate', 1)):
        weights[name + '_codes_int8'] = np.zeros((rows, 256), dtype=np.int64)
        weights[name + '_shift'] = 0
    state = Stage3StudentIntegerState()
    trace = []
    logits = consume_token_and_compute_logits(weights, state, 12, layer_hash_trace=trace)
    assert logits[12] == 193  # round(128 * 384 / 255)
    assert np.count_nonzero(logits) == 1
    assert len(trace) == 2 and trace[0] == trace[1]
    logits = consume_token_and_compute_logits(weights, state, 9)
    assert logits[9] == logits[12] == 193
    assert len(state.attention_keys_int8) == 2
    state.number_of_tokens_consumed = 128
    with pytest.raises(ValueError, match='context'):
        consume_token_and_compute_logits(weights, state, 1)
