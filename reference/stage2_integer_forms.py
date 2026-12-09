"""Integer forms of the Stage 2 student's float tensors: tied token embedding (int8 rows, Q16 row scales) and RMSNorm
weights (int16, Q12). Host oracle for compiler/export_ternary_student_into_eclipse_ir.py and the calculator runtime.

Representation (same convention as reference/integer_llama_reference.py):
  embedding row r:  code = clamp(round(w / (scale_q16[r] / 65536)), -127, 127), scale_q16[r] = ceil(max|row| / 127 * 65536)
  norm weight:      q12 = round(w * 4096), must fit int16 (FAIL_FAST otherwise)
"""

import numpy as np

EMBEDDING_INT8_MAXIMUM_CODE = 127
ROW_SCALE_FIXED_POINT_ONE = 65536  # Q16
NORM_WEIGHT_FIXED_POINT_ONE = 4096  # Q12
INT16_MINIMUM = -32768
INT16_MAXIMUM = 32767


def quantize_embedding_rows_to_int8_with_q16_scales(float_matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Returns (codes int8 [rows, columns], row_scale_q16 int32 [rows]). Raises ValueError on an unusable row scale."""
    if float_matrix.ndim != 2:
        raise ValueError(f"embedding matrix must be 2-D, got shape {float_matrix.shape}")
    row_maximum_absolute = np.abs(float_matrix).max(axis=1)
    exact_row_scale_in_q16_units = row_maximum_absolute / EMBEDDING_INT8_MAXIMUM_CODE * ROW_SCALE_FIXED_POINT_ONE
    if np.any((row_maximum_absolute > 0) & (exact_row_scale_in_q16_units < 1)):
        raise ValueError("an embedding row is too small for a Q16 row scale (its scale is below 1/65536)")
    # Rounded UP: a scale rounded down would let the row maximum exceed code 127 and be clipped (measured, P5-T01.1).
    row_scale_q16 = np.ceil(exact_row_scale_in_q16_units).astype(np.int64)
    all_zero_rows = row_maximum_absolute == 0
    row_scale_q16[all_zero_rows] = 1  # codes are all zero in these rows, so the scale value does not matter
    if row_scale_q16.max() > np.iinfo(np.int32).max:
        raise ValueError("an embedding row scale exceeds int32")
    dequantized_row_scale = row_scale_q16.astype(np.float64) / ROW_SCALE_FIXED_POINT_ONE
    codes = np.clip(np.round(float_matrix / dequantized_row_scale[:, None]), -EMBEDDING_INT8_MAXIMUM_CODE,
                    EMBEDDING_INT8_MAXIMUM_CODE).astype(np.int8)
    return codes, row_scale_q16.astype(np.int32)


def dequantize_embedding_rows_from_int8_with_q16_scales(codes_int8: np.ndarray, row_scale_q16: np.ndarray) -> np.ndarray:
    if codes_int8.dtype != np.int8 or row_scale_q16.dtype != np.int32:
        raise ValueError(f"wrong dtypes: codes {codes_int8.dtype}, row scales {row_scale_q16.dtype}")
    if row_scale_q16.shape != (codes_int8.shape[0],):
        raise ValueError(f"row scales shape {row_scale_q16.shape} does not match {codes_int8.shape[0]} rows")
    return codes_int8.astype(np.float64) * (row_scale_q16.astype(np.float64) / ROW_SCALE_FIXED_POINT_ONE)[:, None]


def quantize_norm_weight_to_int16_q12(float_weights: np.ndarray) -> np.ndarray:
    if float_weights.ndim != 1:
        raise ValueError(f"norm weight must be 1-D, got shape {float_weights.shape}")
    q12_values = np.round(float_weights * NORM_WEIGHT_FIXED_POINT_ONE).astype(np.int64)
    if q12_values.min() < INT16_MINIMUM or q12_values.max() > INT16_MAXIMUM:
        raise ValueError(f"norm weight Q12 value outside int16: min {q12_values.min()}, max {q12_values.max()}")
    return q12_values.astype(np.int16)


def dequantize_norm_weight_from_int16_q12(q12_values: np.ndarray) -> np.ndarray:
    if q12_values.dtype != np.int16:
        raise ValueError(f"norm weights must be int16, got {q12_values.dtype}")
    return q12_values.astype(np.float64) / NORM_WEIGHT_FIXED_POINT_ONE
