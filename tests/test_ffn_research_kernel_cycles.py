"""R44 kernel cycle estimate: hand-computed toy fixtures, unknown handling, refusal rules, and export [host, ESTIMATE].

Expected values below are computed by hand from the documented constants in compiler/estimate_kernel_cycles.py:
  plain-C MAC constant 618.622 cycles, plain-C output constant 3041.966 cycles, archived read penalty 5 cycles.
  E035 measured 256x256 MLT INT8 median 5816 Timer 2 ticks at 32,768 Hz.
"""

import csv
import io
import json

import pytest

from compiler.estimate_kernel_cycles import ESTIMATE_LABEL, ESTIMATOR_REVISION, MEASURED_TABLE_LABEL
from tools.ffn_observatory.research.kernel_cycles import (
    CSV_COLUMNS,
    UNIT_CPU_CYCLES_48MHZ,
    UNIT_TIMER2_TICKS_32768HZ,
    LayerKernelSelection,
    SparsityDeclaration,
    _parse_layer_entry,
    build_kernel_cycle_report,
    estimate_layer_kernel_cycles,
    load_layer_selections,
    main,
    report_to_csv,
    total_layer_cycle_estimates,
)

# Hand computation for a 2-input x 3-output plain-C layer (6 MACs, 3 outputs):
#   6 * 618.622 + 3 * 3041.966 = 3711.732 + 9125.898 = 12837.630 cycles, weights in RAM.
#   Archived weights add 6 * 5 = 30 cycles: 12867.630.
TOY_2X3_RAM_CYCLES = 12837.630
TOY_2X3_ARCHIVED_CYCLES = 12867.630
# Second toy layer 3 x 1: 3 * 618.622 + 1 * 3041.966 = 1855.866 + 3041.966 = 4897.832 cycles.
TOY_3X1_RAM_CYCLES = 4897.832
TOY_TWO_LAYER_TOTAL_CYCLES = 17735.462
E035_MLT_INT8_256X256_TICKS = 5816.0

TOY_2X3 = LayerKernelSelection("toy_a", "plain_c_dense_int8", 2, 3)
TOY_3X1 = LayerKernelSelection("toy_b", "plain_c_dense_int8", 3, 1)
MEASURED_MLT_256 = LayerKernelSelection("mlt_layer", "e035_mlt_int8_256x256", 256, 256)
UNKNOWN_TERNARY = LayerKernelSelection("ternary_layer", "ternary_lut_g4", 256, 256)


def test_plain_c_toy_layer_matches_hand_computation_in_ram_and_archive():
    in_ram = estimate_layer_kernel_cycles(TOY_2X3)
    archived = estimate_layer_kernel_cycles(
        LayerKernelSelection("toy_a", "plain_c_dense_int8", 2, 3, weights_location="archived_flash")
    )
    assert in_ram.cycles == pytest.approx(TOY_2X3_RAM_CYCLES, abs=1e-6)
    assert archived.cycles == pytest.approx(TOY_2X3_ARCHIVED_CYCLES, abs=1e-6)
    assert in_ram.unit == UNIT_CPU_CYCLES_48MHZ
    assert in_ram.label == ESTIMATE_LABEL
    assert in_ram.estimator_revision == ESTIMATOR_REVISION


def test_two_toy_layers_sum_to_hand_total_with_estimate_label():
    estimates = [estimate_layer_kernel_cycles(TOY_2X3), estimate_layer_kernel_cycles(TOY_3X1)]
    assert estimates[1].cycles == pytest.approx(TOY_3X1_RAM_CYCLES, abs=1e-6)
    total = total_layer_cycle_estimates(estimates)
    assert total.value == pytest.approx(TOY_TWO_LAYER_TOTAL_CYCLES, abs=1e-6)
    assert total.label == ESTIMATE_LABEL
    assert total.is_lower_bound is False
    assert total.reason is None


def test_measured_table_kernel_at_its_only_shape_is_labelled_as_cemu_standin():
    estimate = estimate_layer_kernel_cycles(MEASURED_MLT_256)
    assert estimate.cycles == E035_MLT_INT8_256X256_TICKS
    assert estimate.unit == UNIT_TIMER2_TICKS_32768HZ
    assert estimate.label == MEASURED_TABLE_LABEL


def test_unknown_kernel_is_null_with_reason_and_never_free():
    estimate = estimate_layer_kernel_cycles(UNKNOWN_TERNARY)
    assert estimate.cycles is None
    assert estimate.is_unknown
    assert estimate.label == "unknown"
    assert "no cycle model" in estimate.reason
    assert "not counted as free" in estimate.reason


def test_total_refuses_to_sum_when_any_layer_is_unknown():
    estimates = [estimate_layer_kernel_cycles(TOY_2X3), estimate_layer_kernel_cycles(UNKNOWN_TERNARY)]
    total = total_layer_cycle_estimates(estimates)
    assert total.value is None
    assert total.reason.startswith("refused")
    assert total.unknown_layer_names == ("ternary_layer",)


def test_lower_bound_is_allowed_only_on_request_and_is_labelled_as_one():
    estimates = [estimate_layer_kernel_cycles(TOY_2X3), estimate_layer_kernel_cycles(UNKNOWN_TERNARY)]
    total = total_layer_cycle_estimates(estimates, allow_lower_bound=True)
    assert total.value == pytest.approx(TOY_2X3_RAM_CYCLES, abs=1e-6)
    assert total.is_lower_bound is True
    assert total.label == ESTIMATE_LABEL + " lower bound"
    assert "ternary_layer" in total.reason


def test_all_unknown_lower_bound_is_null_not_zero():
    total = total_layer_cycle_estimates([estimate_layer_kernel_cycles(UNKNOWN_TERNARY)], allow_lower_bound=True)
    assert total.value is None
    assert total.value != 0
    assert "not zero" in total.reason


def test_mixed_units_refuse_even_as_a_lower_bound():
    estimates = [estimate_layer_kernel_cycles(TOY_2X3), estimate_layer_kernel_cycles(MEASURED_MLT_256)]
    for allow_lower_bound in (False, True):
        total = total_layer_cycle_estimates(estimates, allow_lower_bound=allow_lower_bound)
        assert total.value is None
        assert "mix units" in total.reason


def test_measured_table_is_not_extrapolated_to_other_shapes():
    estimate = estimate_layer_kernel_cycles(
        LayerKernelSelection("half_width", "e035_mlt_int8_256x256", 128, 256)
    )
    assert estimate.cycles is None
    assert "not extrapolated" in estimate.reason


def test_measured_table_with_archived_weights_is_unknown_not_the_ram_value():
    estimate = estimate_layer_kernel_cycles(
        LayerKernelSelection("mlt_archived", "e035_mlt_int8_256x256", 256, 256, weights_location="archived_flash")
    )
    assert estimate.cycles is None
    assert "archived-flash" in estimate.reason


def test_declared_sparsity_does_not_zero_the_dense_plain_c_cost():
    # A naive implementation that scales cost by the active fraction would return 0 here.
    fully_inactive_inputs = LayerKernelSelection(
        "toy_a", "plain_c_dense_int8", 2, 3, sparsity=SparsityDeclaration(active_input_features=0)
    )
    estimate = estimate_layer_kernel_cycles(fully_inactive_inputs)
    assert estimate.cycles == pytest.approx(TOY_2X3_RAM_CYCLES, abs=1e-6)
    assert estimate.cycles != 0
    assert any("not applied" in assumption for assumption in estimate.assumptions)


def test_declared_sparsity_on_measured_table_kernel_is_unknown():
    sparse_measured = LayerKernelSelection(
        "mlt_sparse", "e035_mlt_int8_256x256", 256, 256, sparsity=SparsityDeclaration(active_input_features=32)
    )
    estimate = estimate_layer_kernel_cycles(sparse_measured)
    assert estimate.cycles is None
    assert "no sparsity model" in estimate.reason


@pytest.mark.parametrize(
    "construct",
    [
        lambda: LayerKernelSelection("", "plain_c_dense_int8", 2, 3),
        lambda: LayerKernelSelection("x", "plain_c_dense_int8", 0, 3),
        lambda: LayerKernelSelection("x", "plain_c_dense_int8", True, 3),
        lambda: LayerKernelSelection("x", "plain_c_dense_int8", 2, 3, weights_location="flash"),
        lambda: LayerKernelSelection(
            "x", "plain_c_dense_int8", 2, 3, sparsity=SparsityDeclaration(active_input_features=3)
        ),
        lambda: LayerKernelSelection(
            "x", "plain_c_dense_int8", 2, 3, sparsity=SparsityDeclaration(active_output_features=-1)
        ),
    ],
)
def test_invalid_layer_configuration_fails_fast(construct):
    with pytest.raises(ValueError):
        construct()


def test_empty_layer_list_is_rejected_for_totals_and_reports():
    with pytest.raises(ValueError, match="at least one layer"):
        total_layer_cycle_estimates([])
    with pytest.raises(ValueError, match="at least one layer"):
        build_kernel_cycle_report([])


def test_report_carries_revision_and_only_estimate_or_table_labels():
    report = build_kernel_cycle_report([TOY_2X3, TOY_3X1, UNKNOWN_TERNARY, MEASURED_MLT_256], allow_lower_bound=True)
    assert report["estimator_revision"] == "r44-kernel-cycles-rev1"
    labels = {layer["label"] for layer in report["layers"]} | {report["total"]["label"]}
    assert labels <= {ESTIMATE_LABEL, MEASURED_TABLE_LABEL, "unknown", ESTIMATE_LABEL + " lower bound"}
    assert "[device]" not in json.dumps(report)


def test_json_report_is_strict_and_unknown_values_are_null():
    report = build_kernel_cycle_report([TOY_2X3, UNKNOWN_TERNARY], allow_lower_bound=True)
    text = json.dumps(report, allow_nan=False)  # NaN or infinity would raise here
    unknown_layer = next(layer for layer in json.loads(text)["layers"] if layer["layer_name"] == "ternary_layer")
    assert unknown_layer["cycles"] is None
    assert unknown_layer["reason"]


def test_csv_leaves_unknown_cells_empty_so_they_never_read_as_zero():
    report = build_kernel_cycle_report([TOY_2X3, UNKNOWN_TERNARY])
    rows = list(csv.DictReader(io.StringIO(report_to_csv(report))))
    assert tuple(rows[0].keys()) == CSV_COLUMNS
    unknown_row = next(row for row in rows if row["layer_name"] == "ternary_layer")
    assert unknown_row["cycles"] == ""
    assert "no cycle model" in unknown_row["reason"]
    total_row = rows[-1]
    assert total_row["layer_name"] == "TOTAL"
    assert total_row["cycles"] == ""
    assert all(row["estimator_revision"] == ESTIMATOR_REVISION for row in rows)


def test_csv_known_values_round_trip_exactly():
    report = build_kernel_cycle_report([TOY_2X3, TOY_3X1])
    rows = list(csv.DictReader(io.StringIO(report_to_csv(report))))
    assert float(rows[0]["cycles"]) == pytest.approx(TOY_2X3_RAM_CYCLES, abs=1e-6)
    assert float(rows[-1]["cycles"]) == pytest.approx(TOY_TWO_LAYER_TOTAL_CYCLES, abs=1e-6)


def test_loader_rejects_unknown_keys_and_non_list_documents(tmp_path):
    bad_key = tmp_path / "bad_key.json"
    bad_key.write_text(json.dumps([{"layer_name": "a", "kernel_name": "plain_c_dense_int8",
                                    "input_features": 2, "output_features": 3, "bitwidth": 8}]))
    with pytest.raises(ValueError, match="unknown keys"):
        load_layer_selections(str(bad_key))
    not_list = tmp_path / "not_list.json"
    not_list.write_text(json.dumps({"layer_name": "a"}))
    with pytest.raises(ValueError, match="non-empty JSON list"):
        load_layer_selections(str(not_list))


def test_parse_layer_entry_rejects_bool_dimensions_and_missing_fields():
    with pytest.raises(ValueError, match="input_features"):
        _parse_layer_entry(
            {"layer_name": "a", "kernel_name": "plain_c_dense_int8", "input_features": True, "output_features": 3},
            0,
        )
    with pytest.raises(ValueError, match="layer_name"):
        _parse_layer_entry({"kernel_name": "plain_c_dense_int8", "input_features": 2, "output_features": 3}, 0)


def test_cli_writes_csv_with_unknown_cell_empty_and_exits_zero(tmp_path):
    layers_path = tmp_path / "layers.json"
    layers_path.write_text(
        json.dumps(
            [
                {"layer_name": "toy_a", "kernel_name": "plain_c_dense_int8", "input_features": 2, "output_features": 3},
                {"layer_name": "ternary_layer", "kernel_name": "ternary_lut_g4",
                 "input_features": 256, "output_features": 256},
            ]
        )
    )
    output_path = tmp_path / "report.csv"
    exit_code = main(["--layers", str(layers_path), "--format", "csv", "--output", str(output_path),
                      "--allow-lower-bound"])
    assert exit_code == 0
    rows = list(csv.DictReader(io.StringIO(output_path.read_text())))
    assert rows[1]["cycles"] == ""
    assert rows[-1]["cycles"] == repr(TOY_2X3_RAM_CYCLES)
    assert rows[-1]["label"] == ESTIMATE_LABEL + " lower bound"


def test_cli_json_total_is_null_without_lower_bound_flag(tmp_path, capsys):
    layers_path = tmp_path / "layers.json"
    layers_path.write_text(
        json.dumps([{"layer_name": "ternary_layer", "kernel_name": "ternary_lut_g4",
                     "input_features": 256, "output_features": 256}])
    )
    assert main(["--layers", str(layers_path)]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["total"]["cycles"] is None
    assert report["total"]["reason"].startswith("refused")


def test_cli_invalid_input_exits_two_with_message(tmp_path, capsys):
    layers_path = tmp_path / "layers.json"
    layers_path.write_text(json.dumps([{"layer_name": "a", "kernel_name": "plain_c_dense_int8",
                                        "input_features": 0, "output_features": 3}]))
    assert main(["--layers", str(layers_path)]) == 2
    assert "input_features" in capsys.readouterr().err


def test_non_object_layer_entry_is_a_type_error():
    with pytest.raises(TypeError, match="JSON object"):
        _parse_layer_entry(["plain_c_dense_int8", 2, 3], 0)
