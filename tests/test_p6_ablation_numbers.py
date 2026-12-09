"""Checks that every number quoted in docs/p6_ablations.md matches the experiment result files."""

import csv
import pathlib

REPOSITORY_ROOT = pathlib.Path(__file__).resolve().parent.parent
ABLATION_DOCUMENT = REPOSITORY_ROOT / "docs" / "p6_ablations.md"


def read_result_rows(experiment_folder_name):
    results_path = REPOSITORY_ROOT / "experiments" / experiment_folder_name / "results.csv"
    with results_path.open(newline="") as results_file:
        return list(csv.DictReader(results_file))


def find_value(result_rows, variant_name, metric_name):
    matching_values = [
        float(row["value"])
        for row in result_rows
        if row["variant_name"] == variant_name and row["metric_name"] == metric_name
    ]
    if not matching_values:
        raise ValueError(f"no row for {variant_name}/{metric_name}")
    if len(set(matching_values)) != 1:
        raise ValueError(f"rows for {variant_name}/{metric_name} disagree: {matching_values}")
    return matching_values[0]


def test_zero_point_saving_and_mlt_speedup_match_e006():
    rows = read_result_rows("E006_int8_kernel_ladder")
    metric = "mlp_inference_kernel_cycles_median_over_31_samples"
    plain_cycles = find_value(rows, "mlp_int8_plain_c", metric)
    zero_point_cycles = find_value(rows, "mlp_int8_zero_point_c", metric)
    mlt_cycles = find_value(rows, "mlp_int8_mlt_asm", metric)
    assert plain_cycles == 13485088
    assert zero_point_cycles == 13158190
    assert mlt_cycles == 2961364
    saving_percent = 100 * (plain_cycles - zero_point_cycles) / plain_cycles
    mlt_speedup = zero_point_cycles / mlt_cycles
    assert f"{saving_percent:.2f} %" in ABLATION_DOCUMENT.read_text()
    assert f"{mlt_speedup:.2f} x" in ABLATION_DOCUMENT.read_text()


def test_flash_resident_weight_penalty_matches_e004():
    rows = read_result_rows("E004_layer_weight_regions")
    metric = "layer_kernel_cycles_median_over_31_samples"
    ram_cycles = find_value(rows, "layer_weights_in_ram", metric)
    vram_cycles = find_value(rows, "layer_weights_in_vram", metric)
    archive_cycles = find_value(rows, "layer_weights_in_arch", metric)
    assert vram_cycles == ram_cycles
    archive_penalty_cycles = archive_cycles - ram_cycles
    archive_penalty_percent = 100 * archive_penalty_cycles / ram_cycles
    assert archive_penalty_cycles == 81920
    assert f"{archive_penalty_percent:.3f} %" in ABLATION_DOCUMENT.read_text()


def test_cost_based_selection_gap_matches_e010():
    rows = read_result_rows("E010_cost_based_kernel_selection")
    selected_cycles = find_value(rows, "mnist_mlp_256_64_64_10", "selected_by_cost_model_cycles")
    best_fixed_cycles = find_value(rows, "mnist_mlp_256_64_64_10", "best_fixed_kernel_cycles")
    gap_ratio = selected_cycles / best_fixed_cycles
    assert f"{gap_ratio:.2f} x" in ABLATION_DOCUMENT.read_text()


def test_hadamard_validation_losses_match_e016():
    rows = read_result_rows("E016_hadamard_rotation")
    no_rotation_loss = find_value(rows, "no_rotation", "final_validation_loss")
    hadamard_loss = find_value(rows, "hadamard", "final_validation_loss")
    assert f"{no_rotation_loss:.6f}" in ABLATION_DOCUMENT.read_text()
    assert f"{hadamard_loss:.6f}" in ABLATION_DOCUMENT.read_text()
    assert hadamard_loss > no_rotation_loss


def test_lut_versus_mlt_layer_ratio_matches_e023():
    rows = read_result_rows("E023_ternary_lut_vs_int8_cycles")
    lut_median_ticks = find_value(rows, "ternary_lut_s2lutop", "layer_med_ticks_32k")
    mlt_median_ticks = find_value(rows, "int8_zero_point_mlt_zpmlt", "layer_med_ticks_32k")
    assert find_value(rows, "ternary_lut_s2lutop", "mismatching_outputs_vs_host") == 0
    assert find_value(rows, "int8_zero_point_mlt_zpmlt", "mismatching_outputs_vs_host") == 0
    ratio = lut_median_ticks / mlt_median_ticks
    assert f"{ratio:.2f} x" in ABLATION_DOCUMENT.read_text()
