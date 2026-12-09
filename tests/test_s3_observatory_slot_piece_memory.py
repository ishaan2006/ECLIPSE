from __future__ import annotations

import numpy as np

from tools.ffn_observatory.research.keyed_memory import (
    KeyedMemorySpec,
    estimate_keyed_memory_cycles,
    run_keyed_memory_episode,
)
from tools.ffn_observatory.research.piece_usage import piece_usage_stats
from tools.ffn_observatory.research.slot_tokens import preview_slot_rewrite


def test_slot_preview_repeated_values_round_trip_and_accounts_for_overhead():
    row = preview_slot_rewrite("351+351", encode_length=len, overhead_tokens=2)
    assert row["rewrite"] == "<n1>+<n1>"
    assert row["repeated_values"] == ["351"]
    assert row["original_value"] == row["rewritten_value"] == 702
    assert row["round_trip"] is True
    assert row["rewrite_token_length_including_overhead"] == len("<n1>+<n1>") + 2


def test_piece_stats_hand_counts_and_exclusions():
    report = piece_usage_stats([[1, 2, 2], [3, 1]], {1: "a", 2: "b", 3: "c", 4: "d"},
                               special_ids=[1], required_fallback_ids=[4])
    assert report["total_tokens"] == 5
    assert report["least_used_eligible"] == [{"id": 3, "piece": "c", "count": 1},
                                              {"id": 2, "piece": "b", "count": 2}]
    assert 1 not in [row["id"] for row in report["least_used_eligible"]]
    assert 4 not in [row["id"] for row in report["least_used_eligible"]]


def test_keyed_memory_hand_computed_write_read_collision_and_estimate_label():
    spec = KeyedMemorySpec(2, 2, 1.0, "none", "retrieve_after_update")
    episode = run_keyed_memory_episode(spec, [([1, 0], [3, 4])])
    np.testing.assert_allclose(episode["reported_retrievals"][0], [3, 4])
    assert episode["oracle_keys_used"] is True
    collision = run_keyed_memory_episode(spec, [([1, 0], [3, 4]), ([1, 0], [5, 6])])
    np.testing.assert_allclose(collision["reported_retrievals"][1], [5, 6])
    estimate = estimate_keyed_memory_cycles(key_dimension=2, value_dimension=2, writes=1, reads=1)
    assert estimate["label"] == "[ESTIMATE]"
    assert estimate["macs"] == 12
