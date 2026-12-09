"""S3-T10.3 measured E035 CEmu cost model values."""
import pytest

from compiler.estimate_kernel_cycles import (
    STAGE3_E035_MEDIAN_TICKS_32K,
    measured_stage3_kernel_cost_ticks_32k,
)


def test_e035_measured_costs_match_recorded_cemu_medians():
    assert measured_stage3_kernel_cost_ticks_32k("mlt_int8") == 5816
    assert measured_stage3_kernel_cost_ticks_32k("bit_plane") == 29261
    assert measured_stage3_kernel_cost_ticks_32k("byte_5_trit") == 183738
    assert measured_stage3_kernel_cost_ticks_32k("byte_4_trit") == 101747
    assert measured_stage3_kernel_cost_ticks_32k("active_skip") == 15809
    assert set(STAGE3_E035_MEDIAN_TICKS_32K) == {
        "bit_plane", "byte_5_trit", "byte_4_trit", "active_skip", "mlt_int8"
    }


def test_e035_cost_model_rejects_unmeasured_shapes_and_names():
    with pytest.raises(ValueError, match="only covers"):
        measured_stage3_kernel_cost_ticks_32k("mlt_int8", 128, 256)
    with pytest.raises(ValueError, match="unknown"):
        measured_stage3_kernel_cost_ticks_32k("unknown")
