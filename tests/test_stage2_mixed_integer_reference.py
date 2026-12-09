"""P4-T11.4.1: unit tests of the INT8 row-scale matrices inside the Stage 2 integer reference (host-int)."""

import numpy as np
import pytest

from reference.stage2_ternary_llama_reference import (
    make_ternary_linear_layer,
    requantize_ternary_layer_to_int8_rows,
    run_int8_row_scale_linear_q16,
)


def _two_row_ternary_layer():
    """Row 0: all +1 with scale 1.0 (Q8.8 256). Row 1: alternating +1/-1 with scale 0.5 (Q8.8 128). Input 256."""
    codes = np.ones((2, 256), dtype=np.int64)
    codes[1, 1::2] = -1
    scales_q88 = np.array([[256, 256], [128, 128]], dtype=np.int64)
    return make_ternary_linear_layer(codes, scales_q88)


def test_requantized_row_scales_and_codes_match_hand_computation():
    layer = requantize_ternary_layer_to_int8_rows(_two_row_ternary_layer())
    # row 0: max |w| = 1.0, so row scale = 1/127 in Q24 = round(2^24 / 127) = 132104
    assert layer.row_scale_q24[0] == 132104
    assert np.all(layer.codes_out_by_in[0] == 127)
    assert layer.row_code_sum[0] == 127 * 256
    # row 1: max |w| = 0.5, so row scale = 0.5/127 in Q24 = round(2^23 / 127) = 66052
    assert layer.row_scale_q24[1] == 66052
    assert np.all(layer.codes_out_by_in[1, 0::2] == 127)
    assert np.all(layer.codes_out_by_in[1, 1::2] == -127)
    assert layer.row_code_sum[1] == 0


def test_int8_linear_matches_the_real_valued_sum_within_half_a_percent():
    ones_q16 = np.full(256, 65536, dtype=np.int64)  # real input 1.0 everywhere
    layer = requantize_ternary_layer_to_int8_rows(_two_row_ternary_layer())
    output_q16 = run_int8_row_scale_linear_q16(ones_q16, layer)
    real_row0, real_row1 = 256.0, 0.0  # sum of w*x: 256 * 1.0 * 1.0 and 0.5 * (128 - 128)
    assert abs(output_q16[0] - real_row0 * 65536) <= 0.005 * real_row0 * 65536
    assert abs(output_q16[1] - real_row1 * 65536) <= 0.005 * real_row0 * 65536


def test_int8_linear_rejects_a_zero_weight_row_before_it_can_divide():
    zero_row_layer = make_ternary_linear_layer(np.zeros((1, 128), dtype=np.int64), np.ones((1, 1), dtype=np.int64))
    with pytest.raises(ValueError, match="all zeros"):
        requantize_ternary_layer_to_int8_rows(zero_row_layer)
