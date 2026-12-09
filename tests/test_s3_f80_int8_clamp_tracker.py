import numpy as np

from tools.ffn_observatory.research.clamp_tracker import track_int8_clamp_occupancy


def test_f80_separates_endpoint_occupancy_from_proven_clipping() -> None:
    report = track_int8_clamp_occupancy(np.array([127, -127, -128], dtype=np.int8), np.array([127.0, -130.0, -128.0]))
    assert report["count_at_plus_127"] == report["count_at_minus_127"] == report["count_at_minus_128"] == 1
    assert report["proven_pre_clamp_overflow_count"] == 2
