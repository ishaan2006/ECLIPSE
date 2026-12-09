"""R42/R43 acceptance using committed goldens and independently calculated toy bounds."""
from pathlib import Path

import pytest

from compiler.export_stage3_student_into_eclipse_ir import load_stage3_ir
from tools.ffn_observatory.research.accumulator_bounds import (
    OperationBound,
    analyze_observed_intermediates,
    analyze_operations,
    analyze_stage3_reference_bounds,
    dot_product_bound,
)
from tools.ffn_observatory.research.integer_gap import pair_row_outcomes, run_integer_golden_cases


def test_integer_reference_replays_every_golden_case_byte_exactly():
    root = Path(__file__).resolve().parents[1]
    model_path = root / "build/S3-T20/model.json"
    if not model_path.exists():
        shared = Path("/Users/ishaandixit/TIG1/build/S3-T20/model.json")
        if shared.exists():
            model_path = shared
        else:
            pytest.skip("build/S3-T20/model.json not built")
    weights = load_stage3_ir(model_path)
    rows = run_integer_golden_cases(weights, root / "golden/stage3")
    assert len(rows) == 3
    assert all(row["label"] == "[host-int]" and row["byte_exact"] for row in rows)


def test_paired_qat_integer_outcomes_keep_missing_unknown_and_zero_real():
    paired = pair_row_outcomes(["correct", "wrong", "missing"],
                               {"correct": True, "wrong": False, "missing": False},
                               {"correct": True, "wrong": False})
    assert paired["status"] == "complete"
    assert paired["counts"] == {"qat_only_correct": 0, "integer_only_correct": 0, "both_correct": 1,
                                 "both_incorrect": 1, "unknown": 1}
    assert paired["integer_minus_qat_correct_count"] is None
    assert paired["rows"][2]["integer_correct"] is None
    assert pair_row_outcomes(["z"], {"z": False}, {"z": False})["counts"]["both_incorrect"] == 1


def test_pairing_rejects_duplicate_ids_and_non_boolean_values():
    with pytest.raises(ValueError, match="unique"):
        pair_row_outcomes(["same", "same"], {}, {})
    with pytest.raises(ValueError, match="bool or null"):
        pair_row_outcomes(["x"], {"x": 0}, {"x": True})


def test_dot_bound_and_first_unsafe_stage_use_python_wide_arithmetic():
    # 3 products each lie in [-2*5, 4*5] = [-10, 20], so the sum lies [-30, 60].
    safe = dot_product_bound(1, "toy_dot", "toy.py:7", 3, -2, 4, 3, 5, accumulator_bits=8)
    assert (safe.minimum, safe.maximum, safe.safe) == (-30, 60, True)
    adversarial = OperationBound(2, "wide_sum", "toy.py:12", 8, 127 + 1, 127 + 1)
    report = analyze_operations([safe, adversarial])
    assert report["status"] == "unsafe"
    assert report["first_unsafe"]["op_name"] == "wide_sum"
    assert report["first_unsafe"]["source_location"] == "toy.py:12"
    assert report["first_unsafe"]["minimum"] == 128


def test_stage3_bounds_flag_first_unsafe_and_observed_first_stage_exactly():
    static = analyze_stage3_reference_bounds()
    assert static["first_unsafe"]["op_name"] == "int8_projection_dot"
    assert static["first_unsafe"]["maximum"] == 16_840_200
    report = analyze_observed_intermediates([
        {"layer": 0, "op_name": "multiply", "source_location": "toy.py:1", "accumulator_bits": 8, "value": 12},
        {"layer": 1, "op_name": "accumulate", "source_location": "toy.py:9", "accumulator_bits": 8, "value": -129},
        {"layer": 2, "op_name": "later", "source_location": "toy.py:15", "accumulator_bits": 8, "value": 0},
    ])
    assert report["first_unsafe"]["layer"] == 1
    assert report["first_unsafe"]["minimum"] == -129
    with pytest.raises(ValueError, match="value/bits/layer"):
        analyze_observed_intermediates([{"layer": 0, "op_name": "x", "source_location": "x.py:1", "accumulator_bits": 8, "value": None}])
