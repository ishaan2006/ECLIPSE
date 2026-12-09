from __future__ import annotations

from tools.ffn_observatory.playback import (
    NeuronStatus,
    PlaybackCaptureConfig,
    PlaybackCaptureRecorder,
    PlaybackReader,
)


class FixtureSource:
    def __init__(self, records: dict[tuple[str, str, int], dict]) -> None:
        self.records = records

    def read_frame(self, sample_id: str, bank_id: str, position: int):
        return self.records.get((sample_id, bank_id, position))


def test_three_token_playback_values_counts_and_causal_shift() -> None:
    sample = {"token_ids": [10, 11, 12]}
    source = FixtureSource({
        ("s", "b", 0): {"values": [0.0, 2.0], "selected_mask": [True, True], "expert_choice": 1},
        ("s", "b", 1): {"values": [3.0, 0.0], "selected_mask": [True, True], "expert_choice": 0},
        ("s", "b", 2): {"values": [-1.0, 4.0], "selected_mask": [True, True], "expert_choice": 1},
    })
    reader = PlaybackReader(source, {"s": sample})

    frames = reader.frames("s", "b", limit=3)
    assert [f.neuron_values for f in frames] == [(0.0, 2.0), (3.0, 0.0), (-1.0, 4.0)]
    assert [f.cumulative_activation_counts for f in frames] == [(0, 1), (1, 1), (2, 2)]
    assert [(f.token_id, f.predicted_next_token_id) for f in frames] == [(10, 11), (11, 12), (12, None)]
    assert [f.expert_choice for f in frames] == [1, 0, 1]


def test_frame_reader_instantaneous_and_cumulative() -> None:
    """Named ledger test for instantaneous magnitudes and cumulative activation counts."""
    test_three_token_playback_values_counts_and_causal_shift()


def test_unrouted_uncaptured_and_selected_zero_are_distinct() -> None:
    source = FixtureSource({
        ("s", "b", 0): {"values": [0.0, 0.0], "selected_mask": [True, False]},
        ("s", "b", 1): {"values": [7.0, 8.0], "routed": False, "expert_choice": 3},
    })
    reader = PlaybackReader(source, {"s": {"token_ids": [4, 5, 6]}})
    zero, unrouted, missing = reader.frames("s", "b", limit=3)

    assert zero.neuron_statuses == (NeuronStatus.SELECTED_ZERO, NeuronStatus.UNCAPTURED)
    assert zero.neuron_values == (0.0, 0.0)
    assert unrouted.neuron_statuses == (NeuronStatus.UNROUTED, NeuronStatus.UNROUTED)
    assert unrouted.neuron_values == (7.0, 8.0)
    assert missing.neuron_statuses == ()
    assert missing.neuron_values == ()
    assert missing.complete is False


def test_frame_statuses_unrouted_and_uncaptured() -> None:
    """Named ledger test for unrouted, uncaptured, and selected-zero status distinctions."""
    test_unrouted_uncaptured_and_selected_zero_are_distinct()


def test_frame_cache_is_bounded_and_frames_support_ranges() -> None:
    source = FixtureSource({
        ("s", "b", p): {"values": [float(p)], "selected_mask": [True]}
        for p in range(5)
    })
    reader = PlaybackReader(source, {"s": {"token_ids": [0, 1, 2, 3, 4]}}, max_cached_frames=2)
    assert [frame.position for frame in reader.frames("s", "b", start=2, limit=2)] == [2, 3]
    assert reader.cached_frame_count == 2


def test_playback_capture_mode_saves_all_channels_and_enforces_caps() -> None:
    config = PlaybackCaptureConfig(
        sample_ids=("sample-0", "sample-1"),
        bank_ids=("layer:0/routed:0",),
        max_samples=2,
        max_tokens=3,
        max_bytes=500,
    )
    recorder = PlaybackCaptureRecorder(config)

    # Register sample
    assert recorder.register_sample("sample-0", [101, 102, 103], [102, 103, 104]) is True
    # Unlisted sample rejected by filter
    assert recorder.register_sample("unlisted-sample", [1, 2, 3]) is False

    # Record frames with zeros included
    assert recorder.record_frame(
        sample_id="sample-0", bank_id="layer:0/routed:0", position=0,
        values=[0.0, 3.5, 0.0], selected_mask=[True, True, False],
        expert_choice=0, observation_mask=True, routed=True,
    ) is True

    frame0 = recorder.read_frame("sample-0", "layer:0/routed:0", 0)
    assert frame0 is not None
    assert frame0["values"] == [0.0, 3.5, 0.0]  # zeros preserved

    # Position exceeding max_tokens cap (max_tokens=3 -> position 3 is rejected)
    assert recorder.record_frame(
        sample_id="sample-0", bank_id="layer:0/routed:0", position=3,
        values=[1.0, 2.0, 3.0],
    ) is False

    # Serialization round-trip
    payload = recorder.to_dict()
    restored = PlaybackCaptureRecorder.from_dict(payload, config)
    restored_frame0 = restored.read_frame("sample-0", "layer:0/routed:0", 0)
    assert restored_frame0 == frame0

