from __future__ import annotations

import pytest

from tools.ffn_observatory.research.soft_decay_view import build_soft_decay_schedule, render_schedule_html


def _round(round_id: str, weights: dict[str, float], **kwargs: object) -> dict:
    return {"round_id": round_id, "configured_weights": weights, "mastered_buckets": ["mastered"],
            "sampling_floor": 0.1, "weight_change_reasons": {}, **kwargs}


def test_schedule_uses_hand_computed_configured_probabilities_and_realized_frequencies() -> None:
    first = _round("r0", {"mastered": 1.0, "hard": 3.0}, realized={"bucket_counts": {"mastered": 1, "hard": 3}})
    second = _round("r1", {"mastered": 1.0, "hard": 1.0}, weight_change_reasons={"hard": "reduce replay after success"},
                    realized={"bucket_counts": {"mastered": 3, "hard": 1}})
    schedule = build_soft_decay_schedule({"rounds": [first, second]})
    assert schedule["rounds"][0]["configured_probabilities"] == {"mastered": 0.25, "hard": 0.75}
    assert schedule["rounds"][0]["realized_probabilities"] == {"mastered": 0.25, "hard": 0.75}
    assert schedule["rounds"][1]["configured_probabilities"] == {"mastered": 0.5, "hard": 0.5}
    assert schedule["rounds"][1]["realized_probabilities"] == {"mastered": 0.75, "hard": 0.25}


def test_missing_realized_data_is_null_not_configured_frequency() -> None:
    row = _round("r0", {"mastered": 1.0, "hard": 3.0})
    schedule = build_soft_decay_schedule({"rounds": [row]})
    assert schedule["rounds"][0]["realized_probabilities"] is None
    assert schedule["rounds"][0]["realized_weights"] is None
    assert "null" in render_schedule_html(schedule)


def test_floor_and_change_reason_are_enforced() -> None:
    bad_floor = _round("r0", {"mastered": 0.05, "hard": 0.95})
    with pytest.raises(ValueError, match="below the configured sampling floor"):
        build_soft_decay_schedule({"rounds": [bad_floor]})
    before = _round("r0", {"mastered": 1.0, "hard": 1.0})
    after = _round("r1", {"mastered": 1.0, "hard": 2.0})
    with pytest.raises(ValueError, match="without a reason"):
        build_soft_decay_schedule({"rounds": [before, after]})


def test_invalid_realized_count_and_zero_realized_total_do_not_become_fake_frequencies() -> None:
    invalid = _round("r0", {"mastered": 1.0, "hard": 1.0}, realized={"bucket_counts": {"mastered": -1}})
    with pytest.raises(ValueError, match="non-negative integer"):
        build_soft_decay_schedule({"rounds": [invalid]})
    empty = _round("r0", {"mastered": 1.0, "hard": 1.0}, realized={"bucket_counts": {"mastered": 0, "hard": 0}})
    schedule = build_soft_decay_schedule({"rounds": [empty]})
    assert schedule["rounds"][0]["realized_probabilities"] is None
