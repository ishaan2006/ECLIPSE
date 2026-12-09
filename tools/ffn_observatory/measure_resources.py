"""Resource measurements for FFN Observatory collection (F11). Every number is labelled [host].

What is measured, per device (CPU, MPS), for one checkpoint and one explicit input file:
1. Wall-time overhead: a plain forward, an observed forward that computes reductions in memory, and a full collection
   that also writes the run directory. Warm-up is excluded; repetition values are kept in the report.
2. Peak resident memory of each condition, measured in a separate child process so that ``ru_maxrss`` is not
   contaminated by earlier conditions. Compared with the theoretical aggregate-state bound plus the measured plain
   baseline (the interpreter, torch, and model already resident).
3. Run-directory disk use by file category, and bytes per observation.

Trace shards are not produced by the collector (its manifest sets ``trace_policy = off``), so trace bytes are reported
as ``null`` (not collected), never 0.

Usage (from the repository root):
    PYTHONPATH=$PWD .venv/bin/python -m tools.ffn_observatory.measure_resources measure \
        --config train/configs/stage3_final.json --checkpoint CHECKPOINT.pt --input INPUT.jsonl \
        --input-provenance PROVENANCE.json --devices cpu,mps --repetitions 5 \
        --work-directory build/ffn_observatory_f11 --output-json REPORT.json --output-markdown REPORT.md
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import platform
import subprocess
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch

from tools.ffn_observatory.adapters import stage3_sequence
from tools.ffn_observatory.runner import (
    build_batches,
    collect_stage3_run,
    load_stage3_config,
    load_stage3_model,
    read_input_records,
    sha256_file,
)
from tools.ffn_observatory.session import ObservationSession
from tools.ffn_observatory.storage import (
    BASE_NEURON_COLUMNS,
    DATABASE_FILE_NAME,
    MANIFEST_FILE_NAME,
    WRITER_LOCK_FILE_NAME,
    RunStore,
)

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
RESULT_LABEL = "[host]"
MINIMUM_REPETITIONS = 5
OVERHEAD_TARGET_PERCENT = 20.0
BYTES_PER_INT64_OR_FLOAT64 = 8
CONDITION_PLAIN = "plain"
CONDITION_OBSERVED_IN_MEMORY = "observed_in_memory"
CONDITION_OBSERVED_WITH_RUN_DIRECTORY = "observed_with_run_directory"
CONDITIONS = (CONDITION_PLAIN, CONDITION_OBSERVED_IN_MEMORY, CONDITION_OBSERVED_WITH_RUN_DIRECTORY)
STATUS_MEASURED = "measured"
STATUS_UNAVAILABLE = "unavailable"
BOUND_WITHIN = "within_bound"
BOUND_EXCEEDED = "exceeded"
BOUND_UNKNOWN = "unknown"


# ---------------------------------------------------------------- pure functions (unit-tested)


def summarize_repetitions(values: Sequence[float]) -> dict[str, Any]:
    """Median, min, max, and interquartile range of timed repetitions. Fewer than 5 repetitions is refused."""
    if len(values) < MINIMUM_REPETITIONS:
        raise ValueError(f"need at least {MINIMUM_REPETITIONS} timed repetitions, got {len(values)}")
    if any(not np.isfinite(value) or value < 0 for value in values):
        raise ValueError(f"repetition values must be finite and nonnegative, got {list(values)!r}")
    array = np.asarray(values, dtype=np.float64)
    return {
        "repetitions": len(values),
        "median": float(np.median(array)),
        "min": float(array.min()),
        "max": float(array.max()),
        "iqr": float(np.percentile(array, 75) - np.percentile(array, 25)),
        "values": [float(value) for value in values],
    }


def overhead_percent(observed_median: float | None, plain_median: float | None) -> float | None:
    """Relative wall-time overhead in percent. Missing inputs give None, never 0."""
    if observed_median is None or plain_median is None or plain_median <= 0:
        return None
    return 100.0 * (observed_median / plain_median - 1.0)


def peak_resident_bytes(ru_maxrss_value: int, platform_name: str) -> int:
    """``ru_maxrss`` is bytes on macOS and kilobytes on Linux."""
    if ru_maxrss_value < 0:
        raise ValueError(f"ru_maxrss must be nonnegative, got {ru_maxrss_value}")
    return int(ru_maxrss_value) if platform_name == "darwin" else int(ru_maxrss_value) * 1024


def bytes_per_observation(total_bytes: int | None, observation_rows: int | None) -> float | None:
    if total_bytes is None or observation_rows is None or observation_rows <= 0:
        return None
    return total_bytes / observation_rows


def aggregate_state_bound_bytes(
    *,
    neuron_counts_by_bank: Mapping[str, int],
    optional_count_names_by_bank: Mapping[str, int],
    layer_count: int,
) -> int:
    """Theoretical bytes of the persisted aggregate state, from the schema (storage.py neuron_stats/banks/layer_stats).

    Per neuron: 8 bytes for each base column (6 integer, 3 float sums, 4 moments = 13) plus 8 bytes for each optional
    stage counter the bank has. Per bank: one int64 ``bank_opportunities``. Per layer: one int64 ``opportunities``.
    Histograms are not persisted by the schema, so they add nothing here.
    """
    if layer_count < 0:
        raise ValueError("layer_count must be nonnegative")
    base_columns = len(BASE_NEURON_COLUMNS)
    total = BYTES_PER_INT64_OR_FLOAT64 * layer_count
    for bank_identifier, neuron_count in neuron_counts_by_bank.items():
        optional_count = optional_count_names_by_bank.get(bank_identifier)
        if neuron_count < 0 or optional_count is None or optional_count < 0:
            raise ValueError(f"bank {bank_identifier!r} needs nonnegative neuron and optional counts")
        per_neuron_bytes = BYTES_PER_INT64_OR_FLOAT64 * (base_columns + optional_count)
        total += BYTES_PER_INT64_OR_FLOAT64 + neuron_count * per_neuron_bytes
    return total


def classify_against_bound(measured_bytes: int | None, bound_bytes: int | None) -> str:
    """Unavailable measurements or bounds are ``unknown``; a value above the bound is ``exceeded``."""
    if measured_bytes is None or bound_bytes is None:
        return BOUND_UNKNOWN
    return BOUND_WITHIN if measured_bytes <= bound_bytes else BOUND_EXCEEDED


def disk_bytes_by_file_category(run_directory: Path) -> dict[str, Any]:
    """Sum file sizes under a run directory, grouped by category. Symlinks are not followed."""
    root = Path(run_directory)
    if not root.is_dir():
        raise ValueError(f"run directory does not exist: {root}")
    categories: dict[str, dict[str, int]] = {}
    total_bytes = 0
    total_files = 0
    for directory, _subdirectories, file_names in os.walk(root, followlinks=False):
        for file_name in file_names:
            full_path = os.path.join(directory, file_name)
            relative_path = os.path.relpath(full_path, root)
            category = _file_category(relative_path)
            size = os.path.getsize(full_path)
            bucket = categories.setdefault(category, {"files": 0, "bytes": 0})
            bucket["files"] += 1
            bucket["bytes"] += size
            total_files += 1
            total_bytes += size
    return {"total_bytes": total_bytes, "total_files": total_files, "categories": categories}


def _file_category(relative_path: str) -> str:
    parts = Path(relative_path).parts
    name = parts[-1]
    if name == MANIFEST_FILE_NAME:
        return "manifest_json"
    if name.startswith(DATABASE_FILE_NAME):
        return "aggregate_database"
    if name == WRITER_LOCK_FILE_NAME:
        return "writer_lock"
    if name.endswith(".parquet") or "trace" in parts[:-1]:
        return "trace_shards"
    return "other"


def unavailable_device_section(device: str, reason: str) -> dict[str, Any]:
    """Explicit unknowns: every measured field is null, never 0."""
    return {"device": device, "status": STATUS_UNAVAILABLE, "reason": reason, "conditions": None, "memory": None,
            "disk": None}


# ---------------------------------------------------------------- measurement child (one process per condition)


def _synchronize(device: str) -> None:
    if device == "mps":
        torch.mps.synchronize()


def _mps_available() -> bool:
    return bool(torch.backends.mps.is_available())


def _timed_repetitions(run_once: Callable[[int], None], device: str, repetitions: int) -> list[float]:
    """Index 0 is an untimed warm-up; indices 1..repetitions are timed."""
    run_once(0)
    durations: list[float] = []
    for index in range(1, repetitions + 1):
        _synchronize(device)
        started = time.perf_counter()
        run_once(index)
        _synchronize(device)
        durations.append(time.perf_counter() - started)
    return durations


def run_child(arguments: argparse.Namespace) -> dict[str, Any]:
    """Measure one condition on one device inside this process. Prints nothing; the parent reads the returned dict."""
    device = arguments.device
    if device == "mps" and not _mps_available():
        raise RuntimeError("MPS requested but torch.backends.mps.is_available() is False")
    config = load_stage3_config(arguments.config)
    records = read_input_records(
        arguments.input, vocabulary_size=config.vocab_size, max_sequence_length=config.max_seq_len
    )
    observation_rows = sum(len(record.token_ids) for record in records)
    repetitions = arguments.repetitions
    load_durations: list[float] = []
    model = None
    for index in range(repetitions + 1):  # first load is the warm-up
        _synchronize(device)
        started = time.perf_counter()
        model, _provenance = load_stage3_model(arguments.config, arguments.checkpoint, device)
        _synchronize(device)
        if index > 0:
            load_durations.append(time.perf_counter() - started)
    rss_after_load = peak_resident_bytes(_ru_maxrss(), sys.platform)
    batches = list(build_batches(records, batch_size=arguments.batch_size, pad_token_id=0))
    last_run_directory: str | None = None
    committed_batches: int | None = None

    if arguments.condition == CONDITION_PLAIN:
        def run_once(_index: int) -> None:
            for _context, tokens in batches:
                with torch.no_grad():
                    model(torch.as_tensor(tokens, dtype=torch.long, device=device))

        durations = _timed_repetitions(run_once, device, repetitions)
    elif arguments.condition == CONDITION_OBSERVED_IN_MEMORY:
        topology = stage3_sequence.build_topology(model.config.to_dict(), model_fingerprint="f11-measure-in-memory")

        def run_once(_index: int) -> None:
            session = ObservationSession(topology, commit_sink=lambda _record: None)
            for context, tokens in batches:
                session.begin_batch(context)
                stage3_sequence.attach_session(model, session)
                try:
                    with torch.no_grad():
                        model(torch.as_tensor(tokens, dtype=torch.long, device=device))
                    session.end_batch()
                except BaseException:
                    session.abort_batch()
                    raise
                finally:
                    stage3_sequence.detach_session(model)

        durations = _timed_repetitions(run_once, device, repetitions)
    elif arguments.condition == CONDITION_OBSERVED_WITH_RUN_DIRECTORY:
        # A unique session folder per child process: collect_stage3_run refuses existing run directories.
        run_root = Path(arguments.work_directory) / "runs" / device / f"session_{os.getpid()}_{time.time_ns()}"
        summaries: dict[int, Any] = {}

        def run_once(index: int) -> None:
            run_directory = run_root / f"rep_{index:02d}"
            # collect_stage3_run loads the model itself, so the separately measured load time is subtracted below.
            summaries[index] = collect_stage3_run(
                config_path=arguments.config,
                checkpoint_path=arguments.checkpoint,
                input_path=arguments.input,
                output_directory=run_directory,
                device=device,
                batch_size=arguments.batch_size,
                repository_root=REPOSITORY_ROOT,
                input_provenance=arguments.input_provenance,
            )

        raw_durations = _timed_repetitions(run_once, device, repetitions)
        load_median = float(np.median(load_durations))
        durations = [value - load_median for value in raw_durations]
        last_index = max(summaries)
        last_run_directory = str(summaries[last_index].run_directory)
        committed_batches = summaries[last_index].committed_batches
        durations_including_load = raw_durations
    else:
        raise ValueError(f"unknown condition {arguments.condition!r}")

    result: dict[str, Any] = {
        "condition": arguments.condition,
        "device": device,
        "repetition_seconds": durations,
        "load_seconds": load_durations,
        "observation_rows": observation_rows,
        "batch_count": len(batches),
        "peak_resident_bytes_after_load": rss_after_load,
        "peak_resident_bytes_final": peak_resident_bytes(_ru_maxrss(), sys.platform),
        "last_run_directory": last_run_directory,
        "committed_batches_last_run": committed_batches,
    }
    if arguments.condition == CONDITION_OBSERVED_WITH_RUN_DIRECTORY:
        result["repetition_seconds_including_model_load"] = durations_including_load
    return result


def _ru_maxrss() -> int:
    import resource

    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


# ---------------------------------------------------------------- parent: orchestration and report


def _child_command(arguments: argparse.Namespace, condition: str, device: str) -> list[str]:
    return [
        sys.executable, "-m", "tools.ffn_observatory.measure_resources", "child",
        "--condition", condition, "--device", device,
        "--config", str(arguments.config), "--checkpoint", str(arguments.checkpoint),
        "--input", str(arguments.input), "--input-provenance", str(arguments.input_provenance),
        "--work-directory", str(arguments.work_directory), "--repetitions", str(arguments.repetitions),
        "--batch-size", str(arguments.batch_size),
    ]


def _run_child_process(arguments: argparse.Namespace, condition: str, device: str) -> dict[str, Any]:
    environment = dict(os.environ)
    environment["PYTHONPATH"] = str(REPOSITORY_ROOT)
    completed = subprocess.run(
        _child_command(arguments, condition, device), capture_output=True, text=True, cwd=REPOSITORY_ROOT,
        env=environment, check=False,
    )
    if completed.returncode != 0:
        raise RuntimeError(
            f"child {condition} on {device} failed with exit {completed.returncode}: {completed.stderr[-2000:]}"
        )
    return json.loads(completed.stdout.strip().splitlines()[-1])


def inspect_run_directory(run_directory: Path) -> dict[str, Any]:
    """Bound inputs and in-memory cross-check read from the saved run's own schema."""
    store = RunStore.open(Path(run_directory))
    try:
        banks = store.bank_rows()
        neuron_counts = {bank.bank_identifier: bank.neuron_count for bank in banks}
        optional_counts: dict[str, int] = {}
        measured_array_bytes = 0
        scalar_terms = 0
        for bank in banks:
            accumulator = store.read_bank_accumulator(bank.bank_identifier)
            optional_counts[bank.bank_identifier] = len(accumulator.optional_counts)
            for field in dataclasses.fields(accumulator):
                value = getattr(accumulator, field.name)
                if isinstance(value, np.ndarray):
                    measured_array_bytes += int(value.nbytes)
            measured_array_bytes += sum(int(array.nbytes) for array in accumulator.optional_counts.values())
            scalar_terms += BYTES_PER_INT64_OR_FLOAT64  # bank_opportunities
        layer_opportunities = store.layer_opportunities()
        scalar_terms += BYTES_PER_INT64_OR_FLOAT64 * len(layer_opportunities)
        bound = aggregate_state_bound_bytes(
            neuron_counts_by_bank=neuron_counts,
            optional_count_names_by_bank=optional_counts,
            layer_count=len(layer_opportunities),
        )
        return {
            "bank_count": len(banks),
            "neuron_count": sum(neuron_counts.values()),
            "layer_count": len(layer_opportunities),
            "aggregate_state_bound_bytes": bound,
            "measured_in_memory_state_bytes": measured_array_bytes + scalar_terms,
        }
    finally:
        store.close()


def build_device_section(
    device: str,
    child_results: Mapping[str, dict[str, Any]],
    *,
    run_directory: Path,
) -> dict[str, Any]:
    conditions: dict[str, Any] = {}
    plain_median = summarize_repetitions(child_results[CONDITION_PLAIN]["repetition_seconds"])["median"]
    for condition in CONDITIONS:
        child = child_results[condition]
        summary = summarize_repetitions(child["repetition_seconds"])
        summary["overhead_percent_vs_plain_median"] = (
            None if condition == CONDITION_PLAIN else overhead_percent(summary["median"], plain_median)
        )
        summary["observation_rows_per_second_median"] = (
            child["observation_rows"] / summary["median"] if summary["median"] > 0 else None
        )
        summary["load_seconds"] = child["load_seconds"]
        conditions[condition] = summary
    conditions[CONDITION_OBSERVED_WITH_RUN_DIRECTORY]["repetition_seconds_including_model_load"] = (
        child_results[CONDITION_OBSERVED_WITH_RUN_DIRECTORY]["repetition_seconds_including_model_load"]
    )
    overhead_run = conditions[CONDITION_OBSERVED_WITH_RUN_DIRECTORY]["overhead_percent_vs_plain_median"]
    baseline_peak = child_results[CONDITION_PLAIN]["peak_resident_bytes_final"]
    observed_peak = child_results[CONDITION_OBSERVED_WITH_RUN_DIRECTORY]["peak_resident_bytes_final"]
    run_inspection = inspect_run_directory(run_directory)
    allowed_peak = run_inspection["aggregate_state_bound_bytes"] + baseline_peak
    disk = disk_bytes_by_file_category(run_directory)
    observation_rows = child_results[CONDITION_OBSERVED_WITH_RUN_DIRECTORY]["observation_rows"]
    return {
        "device": device,
        "status": STATUS_MEASURED,
        "reason": None,
        "conditions": conditions,
        "overhead_target_percent": OVERHEAD_TARGET_PERCENT,
        "overhead_meets_target": None if overhead_run is None else overhead_run <= OVERHEAD_TARGET_PERCENT,
        "memory": {
            "plain_baseline_peak_resident_bytes": baseline_peak,
            "observed_peak_resident_bytes": observed_peak,
            "observed_peak_minus_plain_bytes": observed_peak - baseline_peak,
            "aggregate_state_bound_bytes": run_inspection["aggregate_state_bound_bytes"],
            "allowed_peak_bytes_bound_plus_baseline": allowed_peak,
            "classification_peak_vs_allowed": classify_against_bound(observed_peak, allowed_peak),
            "measured_in_memory_state_bytes": run_inspection["measured_in_memory_state_bytes"],
            "classification_in_memory_state_vs_bound": classify_against_bound(
                run_inspection["measured_in_memory_state_bytes"], run_inspection["aggregate_state_bound_bytes"]
            ),
            "bank_count": run_inspection["bank_count"],
            "neuron_count": run_inspection["neuron_count"],
            "layer_count": run_inspection["layer_count"],
        },
        "disk": {
            "run_directory": str(run_directory),
            "by_category": disk["categories"],
            "total_bytes": disk["total_bytes"],
            "total_files": disk["total_files"],
            "trace_shards_bytes": None,
            "trace_status": "not_collected (collector trace_policy = off)",
            "observation_rows": observation_rows,
            "bytes_per_observation_row": bytes_per_observation(disk["total_bytes"], observation_rows),
        },
    }


def _machine_description() -> dict[str, Any]:
    def sysctl(name: str) -> str | None:
        try:
            completed = subprocess.run(["sysctl", "-n", name], capture_output=True, text=True, check=True, timeout=10)
        except (OSError, subprocess.SubprocessError):
            return None
        return completed.stdout.strip() or None

    memory_text = sysctl("hw.memsize")
    return {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu_brand": sysctl("machdep.cpu.brand_string"),
        "memory_bytes": int(memory_text) if memory_text and memory_text.isdigit() else None,
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "numpy": np.__version__,
        "mps_available": _mps_available(),
    }


def measure(arguments: argparse.Namespace) -> dict[str, Any]:
    if arguments.repetitions < MINIMUM_REPETITIONS:
        raise ValueError(f"--repetitions must be at least {MINIMUM_REPETITIONS}, got {arguments.repetitions}")
    arguments.work_directory = Path(arguments.work_directory).resolve()
    arguments.work_directory.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {
        "label": RESULT_LABEL,
        "repetitions_timed": arguments.repetitions,
        "warm_up_runs_excluded": 1,
        "batch_size": arguments.batch_size,
        "input_path": str(arguments.input),
        "input_sha256": sha256_file(arguments.input),
        "checkpoint_sha256": sha256_file(arguments.checkpoint),
        "config_sha256": sha256_file(arguments.config),
        "machine": _machine_description(),
        "devices": {},
    }
    for device in arguments.devices:
        if device == "mps" and not _mps_available():
            report["devices"][device] = unavailable_device_section(device, "torch.backends.mps.is_available() is False")
            continue
        child_results = {
            condition: _run_child_process(arguments, condition, device) for condition in CONDITIONS
        }
        run_directory = Path(child_results[CONDITION_OBSERVED_WITH_RUN_DIRECTORY]["last_run_directory"])
        report["devices"][device] = build_device_section(device, child_results, run_directory=run_directory)
    return report


def render_markdown(report: Mapping[str, Any]) -> str:
    lines = [f"# F11 measurements {report['label']}", ""]
    lines.append(f"Timed repetitions per condition: {report['repetitions_timed']} (1 warm-up excluded). "
                 f"Batch size: {report['batch_size']}.")
    for device, section in report["devices"].items():
        lines.append("")
        lines.append(f"## {device} {RESULT_LABEL}")
        if section["status"] != STATUS_MEASURED:
            lines.append(f"Unavailable: {section['reason']}. Values are unknown (null), not zero.")
            continue
        lines.append("| condition | median s | min s | max s | IQR s | overhead vs plain | rows/s (median) |")
        lines.append("|---|---|---|---|---|---|---|")
        for condition, summary in section["conditions"].items():
            overhead = summary["overhead_percent_vs_plain_median"]
            overhead_text = "baseline" if overhead is None and condition == CONDITION_PLAIN else (
                "unknown" if overhead is None else f"{overhead:.1f}%")
            rows_per_second = summary["observation_rows_per_second_median"]
            lines.append(
                f"| {condition} | {summary['median']:.4f} | {summary['min']:.4f} | {summary['max']:.4f} | "
                f"{summary['iqr']:.4f} | {overhead_text} | "
                f"{'unknown' if rows_per_second is None else f'{rows_per_second:.1f}'} |"
            )
        lines.append("")
        lines.append("Repetition seconds: " + "; ".join(
            f"{condition}: {[round(value, 4) for value in summary['values']]}"
            for condition, summary in section["conditions"].items()))
        memory = section["memory"]
        lines.append("")
        lines.append(f"Memory {RESULT_LABEL}: plain peak {memory['plain_baseline_peak_resident_bytes']} B; "
                     f"observed peak {memory['observed_peak_resident_bytes']} B; aggregate bound "
                     f"{memory['aggregate_state_bound_bytes']} B; allowed (bound + baseline) "
                     f"{memory['allowed_peak_bytes_bound_plus_baseline']} B; classification "
                     f"{memory['classification_peak_vs_allowed']}; in-memory state "
                     f"{memory['measured_in_memory_state_bytes']} B vs bound "
                     f"({memory['classification_in_memory_state_vs_bound']}).")
        disk = section["disk"]
        lines.append("")
        lines.append(f"Disk {RESULT_LABEL} (run directory): total {disk['total_bytes']} B in {disk['total_files']} "
                     f"files; trace shards {disk['trace_shards_bytes']} ({disk['trace_status']}); "
                     f"bytes per observation row {disk['bytes_per_observation_row']:.2f}.")
        lines.append("")
        lines.append("| file category | files | bytes |")
        lines.append("|---|---|---|")
        for category, bucket in sorted(disk["by_category"].items()):
            lines.append(f"| {category} | {bucket['files']} | {bucket['bytes']} |")
    lines.append("")
    return "\n".join(lines)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    subcommands = parser.add_subparsers(dest="command", required=True)

    shared = argparse.ArgumentParser(add_help=False)
    shared.add_argument("--config", required=True, type=Path)
    shared.add_argument("--checkpoint", required=True, type=Path)
    shared.add_argument("--input", required=True, type=Path)
    shared.add_argument("--input-provenance", required=True, type=Path)
    shared.add_argument("--work-directory", required=True, type=Path)
    shared.add_argument("--repetitions", type=int, default=MINIMUM_REPETITIONS)
    shared.add_argument("--batch-size", type=int, default=8)

    measure_parser = subcommands.add_parser("measure", parents=[shared], help="run all conditions on each device")
    measure_parser.add_argument("--devices", default="cpu,mps", help="comma-separated: cpu, mps")
    measure_parser.add_argument("--output-json", required=True, type=Path)
    measure_parser.add_argument("--output-markdown", required=True, type=Path)

    child_parser = subcommands.add_parser("child", parents=[shared], help="internal: one condition, one process")
    child_parser.add_argument("--condition", required=True, choices=CONDITIONS)
    child_parser.add_argument("--device", required=True, choices=["cpu", "mps"])
    return parser


def main(argv: list[str] | None = None) -> int:
    arguments = _build_parser().parse_args(argv)
    if arguments.command == "child":
        print(json.dumps(run_child(arguments), sort_keys=True))
        return 0
    arguments.devices = [device.strip() for device in arguments.devices.split(",") if device.strip()]
    if not arguments.devices or any(device not in ("cpu", "mps") for device in arguments.devices):
        raise ValueError(f"--devices must be a comma-separated list of cpu and mps, got {arguments.devices!r}")
    report = measure(arguments)
    arguments.output_json.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    arguments.output_markdown.write_text(render_markdown(report), encoding="utf-8")
    print(json.dumps({"output_json": str(arguments.output_json), "devices": list(report["devices"])}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
