"""P4-T02: checks the plain-C dense INT8 cycle model against CEmu measurements (host only, no emulator run).

E004 is the held-out check: its layer was not used to fit the per-output constant (that came from E006 rung 1).
Measured values are copied from experiments/E004_layer_weight_regions/results.csv and
experiments/E006_int8_kernel_ladder/summary_rungs.md ([CEmu-standin-rom]).
"""

import pytest

from compiler.estimate_kernel_cycles import (
    CYCLES_PER_MULTIPLY_ACCUMULATE_PLAIN_C,
    predict_dense_int8_layer_cycles_plain_c,
    predict_dense_int8_network_cycles_plain_c,
)

MEASURED_E004_LAYER_WEIGHTS_IN_RAM_CYCLES = 9628266
MEASURED_E004_LAYER_WEIGHTS_IN_ARCHIVE_CYCLES = 9710186
MEASURED_E006_RUNG1_MLP_CYCLES = 13485088
MLP_LAYER_SHAPES = [(256, 64), (64, 64), (64, 10)]
E004_LAYER_SHAPE = (256, 64)


def mean_absolute_percentage_error(predicted_values, measured_values):
    if len(predicted_values) != len(measured_values) or not predicted_values:
        raise ValueError("need equal, non-empty lists of predictions and measurements")
    return 100.0 * sum(
        abs(predicted - measured) / measured for predicted, measured in zip(predicted_values, measured_values)
    ) / len(measured_values)


def test_held_out_e004_layer_in_ram_is_within_fifteen_percent():
    predicted = predict_dense_int8_layer_cycles_plain_c(*E004_LAYER_SHAPE, weights_are_in_archived_flash=False)
    assert abs(predicted - MEASURED_E004_LAYER_WEIGHTS_IN_RAM_CYCLES) / MEASURED_E004_LAYER_WEIGHTS_IN_RAM_CYCLES < 0.15


def test_held_out_e004_layer_in_archive_is_within_fifteen_percent():
    predicted = predict_dense_int8_layer_cycles_plain_c(*E004_LAYER_SHAPE, weights_are_in_archived_flash=True)
    assert abs(predicted - MEASURED_E004_LAYER_WEIGHTS_IN_ARCHIVE_CYCLES) / MEASURED_E004_LAYER_WEIGHTS_IN_ARCHIVE_CYCLES < 0.15


def test_archive_penalty_is_exactly_five_cycles_per_weight_read():
    in_ram = predict_dense_int8_layer_cycles_plain_c(256, 64, weights_are_in_archived_flash=False)
    in_archive = predict_dense_int8_layer_cycles_plain_c(256, 64, weights_are_in_archived_flash=True)
    assert in_archive - in_ram == pytest.approx(256 * 64 * 5)


def test_network_prediction_reproduces_the_fitted_rung1_point():
    predicted = predict_dense_int8_network_cycles_plain_c(MLP_LAYER_SHAPES, weights_are_in_archived_flash=False)
    assert predicted == pytest.approx(MEASURED_E006_RUNG1_MLP_CYCLES, rel=1e-6)  # constants are rounded to 3 decimals


def test_held_out_mape_on_e004_is_reported_below_thirty_percent():
    predicted = [
        predict_dense_int8_layer_cycles_plain_c(*E004_LAYER_SHAPE, weights_are_in_archived_flash=False),
        predict_dense_int8_layer_cycles_plain_c(*E004_LAYER_SHAPE, weights_are_in_archived_flash=True),
    ]
    measured = [MEASURED_E004_LAYER_WEIGHTS_IN_RAM_CYCLES, MEASURED_E004_LAYER_WEIGHTS_IN_ARCHIVE_CYCLES]
    assert mean_absolute_percentage_error(predicted, measured) < 30.0


def test_multiply_accumulate_constant_matches_the_e002_derivation():
    assert CYCLES_PER_MULTIPLY_ACCUMULATE_PLAIN_C == pytest.approx(106.25 + 416.202 + 96.17, abs=0.01)


@pytest.mark.parametrize("bad_input_features", [0, -4, 2.5, None])
def test_non_positive_or_non_integer_sizes_are_rejected(bad_input_features):
    with pytest.raises(ValueError, match="number_of_input_features"):
        predict_dense_int8_layer_cycles_plain_c(bad_input_features, 64, weights_are_in_archived_flash=False)


def test_empty_network_is_rejected():
    with pytest.raises(ValueError, match="at least one layer"):
        predict_dense_int8_network_cycles_plain_c([], weights_are_in_archived_flash=False)
