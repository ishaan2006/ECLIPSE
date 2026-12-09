"""Monitor scoring on the frozen F51 probe: acceptance test (written before the monitor).

Overfit monitor: trips when selection accuracy goes UP while the probe accuracy goes DOWN by 2 or more points. Per-class and
per-digit-length accuracies use a zero-denominator rule (null, not zero). The probe is read through the F52 guard as a monitor.
"""

from __future__ import annotations

import pytest

from tools.ffn_observatory.research.monitor_probe import (
    OVERFIT_PROBE_DROP_POINTS,
    aggregate_probe,
    overfit_trip,
    read_frozen_probe_for_monitor,
)
from tools.ffn_observatory.research.split_access import SplitAccessDenied
from tools.ffn_observatory.research.split_registry import freeze_probe_split, probe_registry


def _row(category, digits, correct):
    return {"class": category, "digit_length": digits, "correct": correct}


def test_aggregation_gives_per_class_and_digit_accuracy_with_null_for_empty_buckets() -> None:
    rows = [_row("A", 1, True), _row("A", 1, False), _row("D", 2, True)]
    summary = aggregate_probe(rows)
    assert summary["overall"] == {"rows": 3, "correct": 2, "accuracy": pytest.approx(2 / 3)}
    assert summary["by_class"]["A"]["accuracy"] == pytest.approx(0.5)
    assert summary["by_digit_length"][1]["accuracy"] == pytest.approx(0.5)
    assert summary["by_digit_length"][6]["accuracy"] is None  # empty bucket is unknown, not zero


def test_overfit_trips_only_when_selection_up_and_probe_down_by_two_points() -> None:
    assert OVERFIT_PROBE_DROP_POINTS == 2.0
    assert overfit_trip(selection_delta_points=26.3, probe_delta_points=-2.0)["tripped"] is True
    assert overfit_trip(selection_delta_points=26.3, probe_delta_points=-1.9)["tripped"] is False
    assert overfit_trip(selection_delta_points=-5.0, probe_delta_points=-3.0)["tripped"] is False
    assert overfit_trip(selection_delta_points=26.3, probe_delta_points=None)["tripped"] is None  # unknown, not healthy


def test_probe_is_read_by_monitor_and_refused_for_selection_search(tmp_path) -> None:
    candidate = tmp_path / "cand.jsonl"
    candidate.write_text('{"turns": [{"role": "user", "text": "what is 1 + 1"}, '
                         '{"role": "bot", "text": "<calc>1+1</calc>2."}], "probe_meta": {"digit_length": 1}}\n')
    freeze_probe_split(candidate_path=candidate, frozen_directory=tmp_path / "frozen", overlap_count=0,
                       overlap_report="overlapping_probes=0")
    split_hash = probe_registry(tmp_path / "frozen")["probe"]["sha256"]
    rows = read_frozen_probe_for_monitor(tmp_path / "frozen", purpose="E039 monitor", log_path=tmp_path / "log",
                                         candidate_id="candidate-synthetic", split_hash=split_hash)
    assert len(rows) == 1
    from tools.ffn_observatory.research.split_access import read_split_rows
    with pytest.raises(SplitAccessDenied):
        read_split_rows("probe", principal="selection_search", purpose="tune", registry=probe_registry(tmp_path / "frozen"),
                        log_path=tmp_path / "log")
