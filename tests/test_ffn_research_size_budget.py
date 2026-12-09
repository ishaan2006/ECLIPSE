from pathlib import Path

import pytest

from tools.ffn_observatory.research.size_budget import Artifact, RamAllocation, account_size_budget


def test_sizes_match_stat_and_layer_sum_conserves(tmp_path: Path):
    layer_a = tmp_path / "layer-a.bin"
    layer_b = tmp_path / "layer-b.bin"
    metadata = tmp_path / "metadata.bin"
    layer_a.write_bytes(b"abc")
    layer_b.write_bytes(b"12345")
    metadata.write_bytes(b"xy")
    report = account_size_budget(
        [Artifact("a", str(layer_a), "archive", layer=0), Artifact("b", str(layer_b), "archive", layer=1),
         Artifact("metadata", str(metadata), "archive")],
        [RamAllocation("kv", 6, 0, 3), RamAllocation("scratch", 5, 1, 2),
         RamAllocation("reuse", 4, 3, 4)],
        profile={"version": "fixture-v1", "archive_capacity_bytes": 20, "ram_capacity_bytes": 15},
        packaging_overhead_bytes=1, runtime_overhead_bytes=2,
    )
    assert report["storage_bytes"]["archive"] == layer_a.stat().st_size + layer_b.stat().st_size + metadata.stat().st_size
    assert report["per_layer_storage_bytes"] == {"0": 3, "1": 5}
    assert report["per_layer_sum_bytes"] == report["layer_attributed_storage_bytes"] == 8
    assert report["unattributed_storage_bytes"] == 2
    assert report["peak_simultaneous_ram_bytes"] == 11
    assert report["fit_status"] == "fits"


def test_unknown_overhead_makes_close_fit_verdict_unknown(tmp_path: Path):
    artifact = tmp_path / "payload.bin"
    artifact.write_bytes(b"12345678")
    report = account_size_budget(
        [Artifact("weights", str(artifact), "archive", layer=0)],
        [RamAllocation("state", 9, 0, 1)],
        profile={"version": "target-1", "archive_capacity_bytes": 8, "ram_capacity_bytes": 9},
        packaging_overhead_bytes=None, runtime_overhead_bytes=0,
    )
    assert report["archive_capacity_status"] == "unknown"
    assert report["ram_capacity_status"] == "fits"
    assert report["fit_status"] == "unknown"


def test_missing_and_zero_artifact_are_distinct_and_oversized_appvar_rejected(tmp_path: Path):
    empty = tmp_path / "empty.bin"
    empty.write_bytes(b"")
    missing = tmp_path / "missing.bin"
    base = {"allocations": [], "profile": {"version": "v1", "archive_capacity_bytes": 0, "ram_capacity_bytes": 0},
            "packaging_overhead_bytes": 0, "runtime_overhead_bytes": 0}
    assert account_size_budget([Artifact("empty", str(empty), "archive")], **base)["storage_bytes"]["archive"] == 0
    with pytest.raises(FileNotFoundError):
        account_size_budget([Artifact("missing", str(missing), "archive")], **base)
    oversized = tmp_path / "too-large.bin"
    oversized.write_bytes(b"x" * 65513)
    with pytest.raises(ValueError, match="exceeds"):
        account_size_budget([Artifact("large", str(oversized), "archive", appvar=True)], **base)


def test_invalid_ram_lifetime_is_rejected(tmp_path: Path):
    with pytest.raises(ValueError, match="lifetime"):
        account_size_budget([], [RamAllocation("bad", 1, 2, 2)],
                            profile={"version": "v1"}, packaging_overhead_bytes=0, runtime_overhead_bytes=0)
