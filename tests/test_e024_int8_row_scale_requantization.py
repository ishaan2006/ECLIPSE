"""P4-T11.2.1: host checks of the INT8 row-scale requantization used by program I8ROWS (E024)."""

import importlib.util
from pathlib import Path

import numpy as np

from reference.fnv1a_32 import fnv1a_32

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
SOURCE_PATH = REPOSITORY_ROOT / "experiments/E024_budget_constrained_kernel_choice/source/make_int8_row_scale_layer_appvars.py"
ARTIFACT_DIRECTORY = REPOSITORY_ROOT / "build/P4-T11.2.1/int8_row_scale"


def _load_generator_module():
    specification = importlib.util.spec_from_file_location("e024_int8_row_scale_generator", SOURCE_PATH)
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    return module


def test_requantized_codes_stay_in_int8_range_and_round_within_half_a_step():
    generator = _load_generator_module()
    rng = np.random.default_rng(1)
    dequantized = rng.normal(0.0, 0.03, size=(8, 256))
    codes, row_scale_q24 = generator.requantize_rows_to_int8_with_q24_scales(dequantized)
    assert codes.min() >= -127 and codes.max() <= 127
    step = row_scale_q24[:, None] / 2**24
    assert np.all(np.abs(codes * step - dequantized) <= step / 2 + 1e-12)


def test_all_zero_row_gets_scale_one_and_zero_codes():
    generator = _load_generator_module()
    dequantized = np.zeros((1, 256))
    codes, row_scale_q24 = generator.requantize_rows_to_int8_with_q24_scales(dequantized)
    assert row_scale_q24.tolist() == [1]
    assert not codes.any()


def test_committed_int8_row_scale_golden_matches_its_manifest_hash():
    if not (ARTIFACT_DIRECTORY / "I8RGO.bin").exists():
        return
    golden_bytes = (ARTIFACT_DIRECTORY / "I8RGO.bin").read_bytes()
    assert len(golden_bytes) == 640 * 4
    import json
    manifest = json.loads((ARTIFACT_DIRECTORY / "manifest.json").read_text())
    assert fnv1a_32(golden_bytes) == manifest["expected_output_fnv1a32"]
