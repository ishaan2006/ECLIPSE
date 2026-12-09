"""F51 freeze and F52 registry: acceptance test (written before the freeze tooling).

A probe split is frozen only from a manifest that records a zero owner overlap and whose file hash matches. The guard
recomputes the hash on every read: a changed file is treated as not frozen. Monitors and the E047 audit may read the frozen
probe; selection search may not.
"""

from __future__ import annotations

import hashlib
import json

import pytest

from tools.ffn_observatory.research.split_access import SplitAccessDenied, read_split_rows
from tools.ffn_observatory.research.split_registry import freeze_probe_split, probe_registry


def _candidate(directory):
    directory.mkdir(parents=True)
    rows = [{"turns": [{"role": "user", "text": f"what is {i} + 1"}, {"role": "bot", "text": f"<calc>{i}+1</calc>{i + 1}."}],
             "probe_index": i} for i in range(3)]
    (directory / "candidate_probes.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    (directory / "manifest.json").write_text(json.dumps({"probe_count": 3, "frozen": False}), encoding="utf-8")
    return directory / "candidate_probes.jsonl"


def test_freeze_requires_zero_owner_overlap(tmp_path) -> None:
    candidate = _candidate(tmp_path / "cand")
    with pytest.raises(ValueError, match="zero"):
        freeze_probe_split(candidate_path=candidate, frozen_directory=tmp_path / "frozen", overlap_count=1,
                           overlap_report="probes_checked=3 eval_rows_compared=150 overlapping_probes=1")
    assert not (tmp_path / "frozen").exists()


def test_freeze_records_hash_and_owner_report(tmp_path) -> None:
    candidate = _candidate(tmp_path / "cand")
    manifest = freeze_probe_split(candidate_path=candidate, frozen_directory=tmp_path / "frozen", overlap_count=0,
                                  overlap_report="probes_checked=200 eval_rows_compared=150 overlapping_probes=0")
    expected = hashlib.sha256(candidate.read_bytes()).hexdigest()
    assert manifest["file_sha256"] == expected
    assert manifest["frozen"] is True and manifest["owner_overlap_count"] == 0
    with pytest.raises(FileExistsError):
        freeze_probe_split(candidate_path=candidate, frozen_directory=tmp_path / "frozen", overlap_count=0,
                           overlap_report="again")


def test_registry_reads_frozen_probe_for_monitor_and_refuses_selection(tmp_path) -> None:
    candidate = _candidate(tmp_path / "cand")
    freeze_probe_split(candidate_path=candidate, frozen_directory=tmp_path / "frozen", overlap_count=0,
                       overlap_report="overlapping_probes=0")
    registry = probe_registry(tmp_path / "frozen")
    rows = read_split_rows("probe", principal="monitor", purpose="monitor", registry=registry,
                           log_path=tmp_path / "log", candidate_id="candidate-synthetic",
                           split_hash=registry["probe"]["sha256"])
    assert len(rows) == 3
    with pytest.raises(SplitAccessDenied):
        read_split_rows("probe", principal="selection_search", purpose="tune", registry=registry,
                        log_path=tmp_path / "log")
    rows_e047 = read_split_rows("probe", principal="e047_audit", purpose="E047", registry=registry,
                                log_path=tmp_path / "log", candidate_id="candidate-synthetic",
                                split_hash=registry["probe"]["sha256"])
    assert len(rows_e047) == 3


def test_changed_frozen_file_is_no_longer_frozen(tmp_path) -> None:
    candidate = _candidate(tmp_path / "cand")
    freeze_probe_split(candidate_path=candidate, frozen_directory=tmp_path / "frozen", overlap_count=0,
                       overlap_report="overlapping_probes=0")
    probe = tmp_path / "frozen" / "probes.jsonl"
    probe.write_text(probe.read_text() + "\n", encoding="utf-8")
    registry = probe_registry(tmp_path / "frozen")
    assert registry["probe"]["status"] == "draft"
    with pytest.raises(SplitAccessDenied, match="not frozen"):
        read_split_rows("probe", principal="monitor", purpose="x", registry=registry, log_path=tmp_path / "log")
