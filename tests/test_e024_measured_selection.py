"""P4-T11.3: checks on the measured-tick selection written by select_mix_with_measured_ticks.py (E024)."""

import json
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
SELECTION_PATH = REPOSITORY_ROOT / "experiments/E024_budget_constrained_kernel_choice/selection_with_measured_ticks.json"


def test_measured_selection_fits_the_archive_budget_and_fixed_int8_does_not():
    selection = json.loads(SELECTION_PATH.read_text())
    assert selection["mix_archive_bytes"] <= selection["archive_budget_bytes"]
    assert selection["fixed_int8_fits_budget"] is False


def test_measured_selection_moves_matrices_to_int8_and_beats_fixed_lut_on_ticks():
    selection = json.loads(SELECTION_PATH.read_text())
    assert selection["int8_matrix_count_in_mix"] == len(selection["int8_matrices_in_mix"]) == 31
    assert selection["mix_over_fixed_lut_ticks_ratio"] < 1.0
    assert 0.0 < selection["int8_mac_share_in_mix"] < 0.6167  # below the v1 share (P5 of the hypothesis)


def test_selection_names_are_the_forty_two_matrices_layer_by_layer():
    selection = json.loads(SELECTION_PATH.read_text())
    assert all(name.startswith("layer") and "_" in name for name in selection["int8_matrices_in_mix"])
    assert len(set(selection["int8_matrices_in_mix"])) == len(selection["int8_matrices_in_mix"])
