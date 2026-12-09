"""F11: resource measurement helpers (overhead statistics, memory bound, disk accounting, null-versus-zero rules)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from tools.ffn_observatory import measure_resources as measure
from tools.ffn_observatory.runner import collect_stage3_run
from train.stage3_model import Stage3Config, Stage3LanguageModel

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------- overhead statistics (hand-computed)


def test_repetition_summary_matches_hand_computed_values() -> None:
    summary = measure.summarize_repetitions([1.0, 2.0, 3.0, 4.0, 5.0])
    assert summary["median"] == 3.0
    assert summary["min"] == 1.0 and summary["max"] == 5.0
    # numpy linear percentiles: q75 = 4.0, q25 = 2.0
    assert summary["iqr"] == 2.0
    assert summary["values"] == [1.0, 2.0, 3.0, 4.0, 5.0]


def test_fewer_than_five_repetitions_is_refused() -> None:
    with pytest.raises(ValueError, match="at least 5"):
        measure.summarize_repetitions([1.0, 1.1, 1.2, 1.3])


def test_negative_or_nonfinite_repetition_is_refused() -> None:
    with pytest.raises(ValueError):
        measure.summarize_repetitions([1.0, 1.0, float("nan"), 1.0, 1.0])
    with pytest.raises(ValueError):
        measure.summarize_repetitions([1.0, 1.0, -0.5, 1.0, 1.0])


def test_overhead_percent_hand_values_and_null_not_zero() -> None:
    assert measure.overhead_percent(3.0, 2.0) == pytest.approx(50.0)
    assert measure.overhead_percent(2.0, 2.0) == pytest.approx(0.0)  # a real zero overhead is a number
    assert measure.overhead_percent(None, 2.0) is None  # missing measurement is unknown, not 0
    assert measure.overhead_percent(3.0, None) is None
    assert measure.overhead_percent(3.0, 0.0) is None  # division by zero is unknown


def test_peak_resident_bytes_unit_conversion_by_platform() -> None:
    assert measure.peak_resident_bytes(1024, "darwin") == 1024  # bytes on macOS
    assert measure.peak_resident_bytes(1024, "linux") == 1024 * 1024  # kilobytes on Linux
    with pytest.raises(ValueError):
        measure.peak_resident_bytes(-1, "darwin")


# ---------------------------------------------------------------- memory bound


def test_aggregate_bound_matches_hand_computed_toy() -> None:
    # Base columns per neuron = 13 (6 integer + 3 float sums + 4 moments), 8 bytes each.
    # bank A: 3 neurons, 2 optional stage counters -> 8 + 3 * 8 * (13 + 2) = 8 + 360 = 368
    # bank B: 2 neurons, 0 optional counters        -> 8 + 2 * 8 * 13     = 8 + 208 = 216
    # one layer opportunity counter                  -> 8
    bound = measure.aggregate_state_bound_bytes(
        neuron_counts_by_bank={"layer:0/routed:0": 3, "layer:0/anchor": 2},
        optional_count_names_by_bank={"layer:0/routed:0": 2, "layer:0/anchor": 0},
        layer_count=1,
    )
    assert bound == 368 + 216 + 8


def test_aggregate_bound_refuses_missing_optional_declaration() -> None:
    with pytest.raises(ValueError, match="needs nonnegative"):
        measure.aggregate_state_bound_bytes(
            neuron_counts_by_bank={"layer:0/anchor": 2}, optional_count_names_by_bank={}, layer_count=1
        )


def test_bound_classification_exceeded_within_and_unknown_are_distinct() -> None:
    assert measure.classify_against_bound(100, 100) == measure.BOUND_WITHIN  # equality is within
    assert measure.classify_against_bound(101, 100) == measure.BOUND_EXCEEDED  # negative case
    assert measure.classify_against_bound(None, 100) == measure.BOUND_UNKNOWN  # unmeasured is not within
    assert measure.classify_against_bound(0, None) == measure.BOUND_UNKNOWN  # missing bound is not zero
    assert measure.classify_against_bound(0, 100) == measure.BOUND_WITHIN  # a real zero is within


def test_unavailable_device_section_has_null_values_not_zeros() -> None:
    section = measure.unavailable_device_section("mps", "no MPS in this test")
    assert section["status"] == measure.STATUS_UNAVAILABLE
    assert section["conditions"] is None and section["memory"] is None and section["disk"] is None
    assert section["reason"] == "no MPS in this test"


def test_bytes_per_observation_is_null_without_observations() -> None:
    assert measure.bytes_per_observation(4096, 0) is None  # zero observations: undefined, not 0
    assert measure.bytes_per_observation(None, 10) is None
    assert measure.bytes_per_observation(4096, 16) == pytest.approx(256.0)


# ---------------------------------------------------------------- disk accounting


def test_disk_accounting_equals_independent_os_walk(tmp_path) -> None:
    run = tmp_path / "run"
    files = {
        "manifest.json": b"{}" * 7,
        "stats.sqlite": b"s" * 4096,
        "stats.sqlite-wal": b"w" * 1000,
        "writer.lock": b"123",
        "trace/part-000001.parquet": b"p" * 333,
        "nested/extra.bin": b"e" * 17,
    }
    for relative, content in files.items():
        target = run / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)

    accounting = measure.disk_bytes_by_file_category(run)

    independent_total = 0
    independent_count = 0
    for directory, _subdirectories, names in os.walk(run):
        for name in names:
            independent_total += os.path.getsize(os.path.join(directory, name))
            independent_count += 1
    assert accounting["total_bytes"] == independent_total == sum(len(c) for c in files.values())
    assert accounting["total_files"] == independent_count == len(files)
    category_total = sum(bucket["bytes"] for bucket in accounting["categories"].values())
    assert category_total == accounting["total_bytes"]
    assert accounting["categories"]["aggregate_database"] == {"files": 2, "bytes": 4096 + 1000}
    assert accounting["categories"]["trace_shards"] == {"files": 1, "bytes": 333}
    assert accounting["categories"]["other"] == {"files": 1, "bytes": 17}


def test_disk_accounting_refuses_missing_directory(tmp_path) -> None:
    with pytest.raises(ValueError, match="does not exist"):
        measure.disk_bytes_by_file_category(tmp_path / "absent")


# ---------------------------------------------------------------- bound formula against a real saved run


def _tiny_config() -> Stage3Config:
    return Stage3Config(
        vocab_size=32, width=16, num_layers=2, layer_types=("mingru", "attn"), kv_dim=8, expert_hidden=16,
        expert_count=2, top_k_mask=4, shared_anchor_units=4, class_factored_head=False, qat=True, max_seq_len=16,
    )


def _write_tiny_fixture(directory: Path) -> tuple[Path, Path, Path, Path]:
    config = _tiny_config()
    config_path = directory / "config.json"
    config_path.write_text(json.dumps(config.to_dict()), encoding="utf-8")
    torch.manual_seed(5)
    model = Stage3LanguageModel(config)
    model.eval()
    checkpoint_path = directory / "state.pt"
    torch.save(model.state_dict(), checkpoint_path)
    records = [
        {"sample_id": "alpha", "token_ids": [1, 2, 3, 4, 5]},
        {"sample_id": "beta", "token_ids": [9, 8, 7]},
        {"sample_id": "gamma", "token_ids": [0, 31, 15, 15, 2, 6, 6]},
    ]
    input_path = directory / "records.jsonl"
    input_path.write_text("\n".join(json.dumps(record) for record in records) + "\n", encoding="utf-8")
    provenance_path = directory / "provenance.json"
    provenance_path.write_text(json.dumps({"external_token_ids": True,
                                           "vocabulary_provenance": "synthetic test vocabulary"}), encoding="utf-8")
    return config_path, checkpoint_path, input_path, provenance_path


def test_schema_bound_equals_measured_array_bytes_of_a_real_saved_run(tmp_path) -> None:
    config_path, checkpoint_path, input_path, provenance_path = _write_tiny_fixture(tmp_path)
    summary = collect_stage3_run(
        config_path=config_path, checkpoint_path=checkpoint_path, input_path=input_path,
        output_directory=tmp_path / "run", batch_size=2, repository_root=REPOSITORY_ROOT,
        input_provenance=provenance_path,
    )
    inspection = measure.inspect_run_directory(summary.run_directory)
    # Hand value: 2 layers x (2 experts x (16 - 4) routed + 4 anchor) = 2 x 28 = 56 neurons (same count as
    # tests/test_ffn_observatory_stage3.py::test_collect_inspect_export_reopen_end_to_end).
    assert inspection["neuron_count"] == 56
    # The formula counts the persisted columns; the in-memory accumulators must hold exactly that many bytes.
    assert inspection["measured_in_memory_state_bytes"] == inspection["aggregate_state_bound_bytes"]
    assert inspection["aggregate_state_bound_bytes"] > 0


def test_bound_one_byte_below_measured_state_is_classified_exceeded(tmp_path) -> None:
    # Negative control: the check is exact, so a bound one byte below the measured state is reported as exceeded.
    config_path, checkpoint_path, input_path, provenance_path = _write_tiny_fixture(tmp_path)
    summary = collect_stage3_run(
        config_path=config_path, checkpoint_path=checkpoint_path, input_path=input_path,
        output_directory=tmp_path / "run", batch_size=2, repository_root=REPOSITORY_ROOT,
        input_provenance=provenance_path,
    )
    inspection = measure.inspect_run_directory(summary.run_directory)
    too_small_bound = inspection["aggregate_state_bound_bytes"] - 1
    assert measure.classify_against_bound(
        inspection["measured_in_memory_state_bytes"], too_small_bound
    ) == measure.BOUND_EXCEEDED


# ---------------------------------------------------------------- end-to-end CLI on CPU (synthetic fixture)


def test_cli_measure_on_cpu_writes_labelled_report_with_null_mps(tmp_path) -> None:
    config_path, checkpoint_path, input_path, provenance_path = _write_tiny_fixture(tmp_path)
    work_directory = tmp_path / "work"
    output_json = tmp_path / "report.json"
    output_markdown = tmp_path / "report.md"
    environment = dict(os.environ, PYTHONPATH=str(REPOSITORY_ROOT))
    completed = subprocess.run(
        [sys.executable, "-m", "tools.ffn_observatory.measure_resources", "measure",
         "--config", str(config_path), "--checkpoint", str(checkpoint_path), "--input", str(input_path),
         "--input-provenance", str(provenance_path), "--work-directory", str(work_directory),
         "--devices", "cpu", "--repetitions", "5", "--batch-size", "2",
         "--output-json", str(output_json), "--output-markdown", str(output_markdown)],
        capture_output=True, text=True, cwd=REPOSITORY_ROOT, env=environment, check=False,
    )
    assert completed.returncode == 0, completed.stderr[-3000:]
    report = json.loads(output_json.read_text(encoding="utf-8"))
    assert report["label"] == "[host]"
    cpu = report["devices"]["cpu"]
    assert cpu["status"] == measure.STATUS_MEASURED
    for condition in measure.CONDITIONS:
        assert len(cpu["conditions"][condition]["values"]) == 5
    assert cpu["conditions"]["plain"]["overhead_percent_vs_plain_median"] is None
    assert cpu["conditions"]["observed_in_memory"]["overhead_percent_vs_plain_median"] is not None

    run_directory = Path(cpu["disk"]["run_directory"])
    independent_total = sum(
        os.path.getsize(os.path.join(directory, name))
        for directory, _subdirectories, names in os.walk(run_directory)
        for name in names
    )
    assert cpu["disk"]["total_bytes"] == independent_total
    assert cpu["disk"]["trace_shards_bytes"] is None  # collector writes no trace shards: unknown, not 0
    assert cpu["disk"]["observation_rows"] == 15
    assert cpu["disk"]["bytes_per_observation_row"] == pytest.approx(independent_total / 15)
    assert "[host]" in output_markdown.read_text(encoding="utf-8")


def test_cli_refuses_fewer_than_five_repetitions(tmp_path) -> None:
    config_path, checkpoint_path, input_path, provenance_path = _write_tiny_fixture(tmp_path)
    environment = dict(os.environ, PYTHONPATH=str(REPOSITORY_ROOT))
    completed = subprocess.run(
        [sys.executable, "-m", "tools.ffn_observatory.measure_resources", "measure",
         "--config", str(config_path), "--checkpoint", str(checkpoint_path), "--input", str(input_path),
         "--input-provenance", str(provenance_path), "--work-directory", str(tmp_path / "work"),
         "--devices", "cpu", "--repetitions", "4",
         "--output-json", str(tmp_path / "r.json"), "--output-markdown", str(tmp_path / "r.md")],
        capture_output=True, text=True, cwd=REPOSITORY_ROOT, env=environment, check=False,
    )
    assert completed.returncode != 0
    assert "at least 5" in completed.stderr
    assert not (tmp_path / "r.json").exists()

