"""L1 checks for experiments/E024 host budget analysis (exact archive arithmetic)."""

import importlib.util
from pathlib import Path

import pytest

ANALYSIS_PATH = Path(__file__).resolve().parents[1] / "experiments/E024_budget_constrained_kernel_choice/source/budget_constrained_kernel_choice_analysis.py"


@pytest.fixture(scope="module")
def analysis_module():
    specification = importlib.util.spec_from_file_location("e024_analysis", ANALYSIS_PATH)
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    return module


def test_ternary_and_int8_matrix_bytes_match_budget_doc(analysis_module):
    # 256 x 640 matrix: 2-bit slots 40,960 + Q8.8 group scales 640*2*2 = 2,560 (budget doc, w1 entry)
    assert analysis_module.ternary_lut_bytes(256, 640) == 43_520
    assert analysis_module.int8_zero_point_bytes(256, 640) == 256 * 640 + 640 * 2


def test_fixed_ternary_archive_total_matches_budget_doc(analysis_module):
    matrices = analysis_module.build_matrix_list()
    total = analysis_module.FIXED_NON_MATRIX_ARCHIVE_BYTES + sum(m["ternary_lut_bytes"] for m in matrices)
    assert total == 1_341_952


def test_fixed_int8_does_not_fit_archive_budget(analysis_module):
    matrices = analysis_module.build_matrix_list()
    total = analysis_module.FIXED_NON_MATRIX_ARCHIVE_BYTES + sum(m["int8_zero_point_bytes"] for m in matrices)
    assert total > analysis_module.ARCHIVE_BUDGET_BYTES


def test_best_feasible_mix_fits_budget_and_moves_most_macs_to_int8(analysis_module):
    matrices = analysis_module.build_matrix_list()
    fixed_lut_bytes = analysis_module.FIXED_NON_MATRIX_ARCHIVE_BYTES + sum(m["ternary_lut_bytes"] for m in matrices)
    budget_left = analysis_module.ARCHIVE_BUDGET_BYTES - fixed_lut_bytes
    chosen = analysis_module.best_feasible_mix(matrices, budget_left)
    extra = sum(matrices[i]["int8_zero_point_bytes"] - matrices[i]["ternary_lut_bytes"] for i in chosen)
    assert extra <= budget_left
    total_macs = sum(m["macs_per_token"] for m in matrices)
    int8_macs = sum(matrices[i]["macs_per_token"] for i in chosen)
    assert int8_macs / total_macs >= 0.40
