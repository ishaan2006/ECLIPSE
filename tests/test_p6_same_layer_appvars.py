"""Re-checks build/P6-T02.1 (written by experiments/E023_ternary_lut_vs_int8_cycles/source) from its files only."""

import json
from pathlib import Path

import numpy as np
import pytest

from reference.ternary_lut_subset_sum_reference import (
    encode_ternary_codes_as_plus_and_minus_masks,
    run_ternary_dense_layer_with_subset_sum_lookup_tables,
)

REPOSITORY_ROOT = Path(__file__).resolve().parent.parent
ARTIFACT_DIRECTORY = REPOSITORY_ROOT / "build" / "P6-T02.1"
OUTPUT_FEATURES, INPUT_FEATURES = 640, 256


@pytest.mark.skipif(not (ARTIFACT_DIRECTORY / "manifest.json").exists(),
                    reason="P6-T02.1 artifacts not built (run experiments/E023_ternary_lut_vs_int8_cycles/source/make_same_layer_appvars.py)")
def test_same_layer_artifacts_agree_between_lut_and_int8_kernels():
    manifest = json.loads((ARTIFACT_DIRECTORY / "manifest.json").read_text())
    assert manifest["weight_bytes_total"] == OUTPUT_FEATURES * INPUT_FEATURES

    zero_point_weights = np.concatenate([
        np.frombuffer((ARTIFACT_DIRECTORY / f"{name}.bin").read_bytes(), dtype=np.uint8)
        for name in manifest["weight_appvars"]
    ]).reshape(OUTPUT_FEATURES, INPUT_FEATURES)
    codes_out_by_in = zero_point_weights.astype(np.int64) - manifest["zero_point"]
    assert set(np.unique(codes_out_by_in)) <= {-1, 0, 1}

    activations_uint8 = np.frombuffer((ARTIFACT_DIRECTORY / "ZPX.bin").read_bytes(), dtype=np.uint8)
    expected_accumulators = np.frombuffer((ARTIFACT_DIRECTORY / "ZPGO.bin").read_bytes(), dtype="<i4")
    assert expected_accumulators.shape == (OUTPUT_FEATURES,)

    lut_accumulators = run_ternary_dense_layer_with_subset_sum_lookup_tables(
        activations_uint8, *encode_ternary_codes_as_plus_and_minus_masks(codes_out_by_in, 4), 4)
    assert np.array_equal(lut_accumulators.astype(np.int64), expected_accumulators.astype(np.int64))
    assert np.any(expected_accumulators != 0), "all accumulators zero: the check would be vacuous"
