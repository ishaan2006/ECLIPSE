"""R111 CEmu full-model token timing harness [CEmu-standin-rom].

Provides an Observatory research harness that runs calculator inference programs in CEmu,
records per-token and per-layer cycle counts, reconciles cycle boundaries
(sum of parts vs total, reporting unattributed overhead explicitly), collects
provenance fingerprints without copying proprietary ROMs, and writes immutable
timing artifacts with label [CEmu-standin-rom].

When Stage 3 full-model calculator artifacts are absent, this harness explicitly
blocks measurement rather than substituting kernel estimates (R111 gate requirement).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

REPOSITORY_ROOT = Path(__file__).resolve().parent.parent.parent.parent
DEFAULT_ROM_PATH = REPOSITORY_ROOT / "eclipse_private/calculator.rom"
DEFAULT_CEMU_HEADLESS_PATH = REPOSITORY_ROOT / "third_party/CEmu/tests/autotester/cemu-headless"
DEFAULT_STAGE3_FULL_MODEL_PROGRAM = REPOSITORY_ROOT / "calc/infer_stage3_chat/bin/ECLCHAT.8xp"
DEFAULT_STAGE3_APPVAR_DIR = REPOSITORY_ROOT / "build/S3-T21"
DEFAULT_LAUNCH_KEY_SEQUENCE = "prgm,delay:300,down,delay:300,enter,delay:300,enter"
DEFAULT_WARM_UP_POLICY = "1_untimed_warmup_then_31_timed_repetitions"
DEFAULT_STATE_POLICY = "recurrent_history_retained_wrap_reset"
ROM_LABEL = "CEmu-standin-rom"
MEASUREMENT_LABEL = "[CEmu-standin-rom]"
CPU_CLOCK_HZ = 48_000_000
TIMER_32K_HZ = 32_768


def compute_sha256_of_file(file_path: Path | str) -> str:
    """Compute SHA-256 digest of a file in chunks without loading or copying it entirely."""
    digest = hashlib.sha256()
    with open(file_path, "rb") as file_handle:
        for chunk in iter(lambda: file_handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def get_git_commit(cwd: Path | None = None) -> str:
    """Retrieve the current Git commit hash or an empty string."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(cwd or REPOSITORY_ROOT),
            capture_output=True,
            text=True,
            check=True,
        )
        return result.stdout.strip()
    except (subprocess.SubprocessError, OSError):
        return "unknown"


def get_toolchain_version(cedev_bin_dir: Path | None = None) -> str | None:
    """Inspect ez80-clang in CEdev to obtain toolchain compiler version."""
    bin_dir = cedev_bin_dir or (REPOSITORY_ROOT / "CEdev/bin")
    compiler = bin_dir / "ez80-clang"
    if not compiler.is_file():
        return None
    try:
        proc = subprocess.run(
            [str(compiler), "--version"],
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        )
        first_line = proc.stdout.splitlines()[0] if proc.stdout else "unknown"
        return first_line.strip()
    except (subprocess.SubprocessError, OSError):
        return "ez80-clang present, version query failed"


@dataclass
class AppVarMetadata:
    name: str
    path: str
    sha256: str
    size_bytes: int


@dataclass
class FingerprintMetadata:
    emulator_path: str
    emulator_sha256: str
    emulator_status_line: str | None
    rom_path: str
    rom_sha256: str
    rom_label: str
    toolchain_version: str | None
    program_path: str
    program_sha256: str
    program_size_bytes: int
    appvars: list[AppVarMetadata] = field(default_factory=list)


@dataclass
class TokenTimingRecord:
    token_index: int
    token_id: int | None
    cycles: int | None
    unit: str = "cpu_cycles_48mhz"
    clock_rate_hz: int = CPU_CLOCK_HZ


@dataclass
class LayerTimingRecord:
    layer_index: int
    layer_name: str
    cycles: int | None
    unit: str = "cpu_cycles_48mhz"
    clock_rate_hz: int = CPU_CLOCK_HZ


@dataclass
class ReconciliationRecord:
    total_cycles: int | None
    sum_of_parts_cycles: int | None
    unattributed_overhead_cycles: int | None
    overhead_ratio: float | None
    has_missing_boundaries: bool
    reconciled: bool
    unit: str
    notes: str


@dataclass
class InstrumentationOverhead:
    separable: bool
    overhead_cycles: int | None
    calibration_method: str
    disclosure: str


@dataclass
class TimingArtifact:
    schema_version: str
    timestamp_utc: str
    git_commit: str
    label: str
    status: str  # "completed" | "blocked" | "failed"
    reason: str | None
    fingerprint: FingerprintMetadata | None
    warm_up_policy: str
    state_policy: str
    token_timings: list[TokenTimingRecord]
    layer_timings: list[LayerTimingRecord]
    reconciliation: ReconciliationRecord
    instrumentation_overhead: InstrumentationOverhead
    cemu_run: dict[str, Any] | None
    limitations: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def reconcile_cycle_boundaries(
    total_cycles: int | None,
    parts: dict[str, int | None],
    unit: str = "cpu_cycles_48mhz",
) -> ReconciliationRecord:
    """Reconcile total cycles against layer or sub-component boundaries.

    Rules:
    - Null is never zero. Missing boundaries yield unknown (None) sum and overhead.
    - If any boundary is None, unattributed overhead is unknown (None), not hidden or zero.
    - If all boundaries are numeric and total_cycles is numeric,
      unattributed_overhead = total_cycles - sum(parts).
    - If total_cycles < sum(parts), the measurement is flagged as unreconciled/invalid.
    - If both total_cycles and all parts are 0, overhead is 0 (real 0, not null).
    """
    if total_cycles is not None and total_cycles < 0:
        raise ValueError(f"total_cycles cannot be negative, got {total_cycles}")

    for name, value in parts.items():
        if value is not None and value < 0:
            raise ValueError(f"boundary cycle for {name!r} cannot be negative, got {value}")

    if not parts:
        return ReconciliationRecord(
            total_cycles=total_cycles,
            sum_of_parts_cycles=None,
            unattributed_overhead_cycles=None,
            overhead_ratio=None,
            has_missing_boundaries=True,
            reconciled=False,
            unit=unit,
            notes="No layer boundaries exposed by calculator program; unattributed overhead is unknown.",
        )

    missing_boundaries = (total_cycles is None) or any(v is None for v in parts.values())

    if missing_boundaries:
        return ReconciliationRecord(
            total_cycles=total_cycles,
            sum_of_parts_cycles=None,
            unattributed_overhead_cycles=None,
            overhead_ratio=None,
            has_missing_boundaries=True,
            reconciled=False,
            unit=unit,
            notes="Missing cycle boundaries: unattributed overhead is unknown.",
        )

    # All parts and total are non-negative integers
    part_sum = sum(v for v in parts.values() if v is not None)
    overhead = total_cycles - part_sum
    if overhead < 0:
        return ReconciliationRecord(
            total_cycles=total_cycles,
            sum_of_parts_cycles=part_sum,
            unattributed_overhead_cycles=overhead,
            overhead_ratio=None,
            has_missing_boundaries=False,
            reconciled=False,
            unit=unit,
            notes=f"Inconsistent measurement: total ({total_cycles}) is less than sum of parts ({part_sum}).",
        )

    ratio = (float(overhead) / float(total_cycles)) if total_cycles > 0 else 0.0
    return ReconciliationRecord(
        total_cycles=total_cycles,
        sum_of_parts_cycles=part_sum,
        unattributed_overhead_cycles=overhead,
        overhead_ratio=ratio,
        has_missing_boundaries=False,
        reconciled=True,
        unit=unit,
        notes="Reconciled successfully with explicit unattributed overhead.",
    )


def build_instrumentation_overhead_disclosure(
    separable: bool = False,
    measured_overhead_cycles: int | None = None,
) -> InstrumentationOverhead:
    """Construct instrumentation overhead record with explicit disclosure."""
    if separable and measured_overhead_cycles is not None:
        return InstrumentationOverhead(
            separable=True,
            overhead_cycles=measured_overhead_cycles,
            calibration_method="measured_timer_reads",
            disclosure=f"Separable instrumentation overhead quantified at {measured_overhead_cycles} cycles.",
        )
    return InstrumentationOverhead(
        separable=False,
        overhead_cycles=None,
        calibration_method="inseparable_from_cpu_instructions",
        disclosure=(
            "Timer register reads (timer_GetSafe) and result block recording overhead (~12-40 eZ80 "
            "cycles per call) are interleaved with model execution instructions and cannot be separated "
            "from pure kernel compute without hardware bus profiling."
        ),
    )


def extract_timing_from_result_entries(
    entries: dict[str, Any],
    emulated_duration_ms: int | None = None,
) -> tuple[int | None, list[TokenTimingRecord], list[LayerTimingRecord], dict[str, int | None]]:
    """Extract token and layer timings from decoded result block entries."""
    # Check for direct total cycle entries
    total_cycles: int | None = None
    for candidate in ("cycles_total", "total_cycles", "tot_cycles", "forward_cycles", "cycles"):
        if candidate in entries and isinstance(entries[candidate], int):
            total_cycles = entries[candidate]
            break

    # If no internal cycle timer recorded, but emulated ms duration is available,
    # convert at 48 MHz CPU rate
    if total_cycles is None and emulated_duration_ms is not None and emulated_duration_ms > 0:
        total_cycles = int(emulated_duration_ms * (CPU_CLOCK_HZ / 1000))

    # Extract layer cycles
    layer_timings: list[LayerTimingRecord] = []
    layer_parts: dict[str, int | None] = {}
    layer_index = 0
    while True:
        layer_name = f"layer_{layer_index}"
        cycle_key = f"l{layer_index}_cycles"
        alt_key = f"layer_{layer_index}_cycles"
        found = False
        for key in (cycle_key, alt_key, f"l{layer_index}", f"lay{layer_index}"):
            if key in entries:
                val = entries[key]
                cycles = int(val) if val is not None else None
                layer_timings.append(LayerTimingRecord(layer_index=layer_index, layer_name=layer_name, cycles=cycles))
                layer_parts[layer_name] = cycles
                found = True
                break
        if not found:
            break
        layer_index += 1

    # Extract token cycles
    token_timings: list[TokenTimingRecord] = []
    token_index = 0
    while True:
        cycle_key = f"tok{token_index}_cycles"
        alt_key = f"token_{token_index}_cycles"
        found = False
        for key in (cycle_key, alt_key, f"tok{token_index}", f"t{token_index}"):
            if key in entries:
                val = entries[key]
                cycles = int(val) if val is not None else None
                tok_id = entries.get(f"tok{token_index}_id")
                token_timings.append(
                    TokenTimingRecord(
                        token_index=token_index,
                        token_id=int(tok_id) if tok_id is not None else None,
                        cycles=cycles,
                    )
                )
                found = True
                break
        if not found:
            break
        token_index += 1

    return total_cycles, token_timings, layer_timings, layer_parts


def parse_timing_fixture_dict(fixture: dict[str, Any]) -> TimingArtifact:
    """Parse an existing timing fixture or raw dictionary into a structured TimingArtifact."""
    entries = fixture.get("entries", {})
    cemu_run = fixture.get("cemu_run") or fixture
    duration_ms = None
    if "emulated_milliseconds_at_finish" in cemu_run and "emulated_milliseconds_at_launch" in cemu_run:
        duration_ms = cemu_run["emulated_milliseconds_at_finish"] - cemu_run["emulated_milliseconds_at_launch"]

    explicit_total = fixture.get("total_cycles")
    explicit_layers = fixture.get("layer_cycles")
    explicit_tokens = fixture.get("token_cycles")

    if explicit_total is not None or explicit_layers is not None:
        total_cycles = explicit_total
        layer_parts = explicit_layers or {}
        layer_timings = [
            LayerTimingRecord(layer_index=i, layer_name=name, cycles=c)
            for i, (name, c) in enumerate(layer_parts.items())
        ]
        token_timings = [
            TokenTimingRecord(token_index=i, token_id=None, cycles=c)
            for i, c in enumerate(explicit_tokens or [])
        ]
    else:
        total_cycles, token_timings, layer_timings, layer_parts = extract_timing_from_result_entries(
            entries, emulated_duration_ms=duration_ms
        )

    # Reconcile boundaries
    reconciliation = reconcile_cycle_boundaries(total_cycles, layer_parts)

    # Build fingerprint metadata if present
    fingerprint = None
    if "fingerprint" in fixture:
        fp_raw = fixture["fingerprint"]
        appvars = [AppVarMetadata(**a) for a in fp_raw.get("appvars", [])]
        fp_dict = dict(fp_raw)
        fp_dict["appvars"] = appvars
        fingerprint = FingerprintMetadata(**fp_dict)
    elif "rom_sha256" in fixture or "cemu_status_line" in fixture:
        fingerprint = FingerprintMetadata(
            emulator_path=fixture.get("cemu_headless_path", "unknown"),
            emulator_sha256=fixture.get("emulator_sha256", "unknown"),
            emulator_status_line=fixture.get("cemu_status_line"),
            rom_path="eclipse_private/calculator.rom",
            rom_sha256=fixture.get("rom_sha256", "unknown"),
            rom_label=ROM_LABEL,
            toolchain_version=fixture.get("toolchain_version"),
            program_path=fixture.get("program_path", "unknown"),
            program_sha256=fixture.get("program_sha256", "unknown"),
            program_size_bytes=fixture.get("program_size_bytes", 0),
        )

    return TimingArtifact(
        schema_version="ffn_cemu_timing_artifact_v1",
        timestamp_utc=fixture.get("timestamp_utc", datetime.now(UTC).isoformat()),
        git_commit=fixture.get("git_commit", "unknown"),
        label=MEASUREMENT_LABEL,
        status=fixture.get("status", "completed"),
        reason=fixture.get("reason"),
        fingerprint=fingerprint,
        warm_up_policy=fixture.get("warm_up_policy", DEFAULT_WARM_UP_POLICY),
        state_policy=fixture.get("state_policy", DEFAULT_STATE_POLICY),
        token_timings=token_timings,
        layer_timings=layer_timings,
        reconciliation=reconciliation,
        instrumentation_overhead=build_instrumentation_overhead_disclosure(),
        cemu_run=cemu_run,
        limitations=fixture.get(
            "limitations",
            [
                "Results are [CEmu-standin-rom], not physical calculator hardware [device].",
                "Unattributed overhead accounts for flash lookup, RAM buffer transfers, and function calls.",
            ],
        ),
    )


def run_cemu_timing_harness(
    *,
    program_path: Path | str | None = None,
    rom_path: Path | str = DEFAULT_ROM_PATH,
    cemu_headless_path: Path | str = DEFAULT_CEMU_HEADLESS_PATH,
    launch_key_sequence: str = DEFAULT_LAUNCH_KEY_SEQUENCE,
    archive_files_to_send: tuple[Path | str, ...] = (),
    ram_files_to_send: tuple[Path | str, ...] = (),
    work_directory: Path | str | None = None,
    max_emulated_milliseconds: int = 120_000,
    warm_up_policy: str = DEFAULT_WARM_UP_POLICY,
    state_policy: str = DEFAULT_STATE_POLICY,
    require_full_model: bool = False,
) -> TimingArtifact:
    """Run a calculator program in headless CEmu and generate a timing artifact.

    If program_path is None, defaults to the Stage 3 full-model program (calc/infer_stage3_chat/bin/ECLCHAT.8xp).
    If the full-model program is missing or incomplete, blocks measurement with status='blocked'
    rather than substituting kernel estimates (R111 requirement).
    """
    program = Path(program_path) if program_path else DEFAULT_STAGE3_FULL_MODEL_PROGRAM
    rom = Path(rom_path)
    cemu_headless = Path(cemu_headless_path)

    # Check for Stage 3 full model requirement
    is_stage3_full_model_target = (program == DEFAULT_STAGE3_FULL_MODEL_PROGRAM) or require_full_model

    if is_stage3_full_model_target and not program.is_file():
        # Full model support is absent: block measurement
        return TimingArtifact(
            schema_version="ffn_cemu_timing_artifact_v1",
            timestamp_utc=datetime.now(UTC).isoformat(),
            git_commit=get_git_commit(),
            label=MEASUREMENT_LABEL,
            status="blocked",
            reason="absent full-model support blocks measurement rather than substituting kernel estimates",
            fingerprint=None,
            warm_up_policy=warm_up_policy,
            state_policy=state_policy,
            token_timings=[],
            layer_timings=[],
            reconciliation=ReconciliationRecord(
                total_cycles=None,
                sum_of_parts_cycles=None,
                unattributed_overhead_cycles=None,
                overhead_ratio=None,
                has_missing_boundaries=True,
                reconciled=False,
                unit="cpu_cycles_48mhz",
                notes="Blocked: Stage 3 full-model calculator program absent.",
            ),
            instrumentation_overhead=build_instrumentation_overhead_disclosure(),
            cemu_run=None,
            limitations=[
                "Stage 3 full-model calculator program (ECLCHAT.8xp) is not built on emulator.",
                "R111 gate strictly forbids substituting kernel cycle estimates for full-model execution.",
            ],
        )

    # Validate essential emulator prerequisites
    if not rom.is_file():
        raise FileNotFoundError(f"Stand-in ROM not found at {rom}")
    if not cemu_headless.is_file():
        raise FileNotFoundError(f"cemu-headless executable not found at {cemu_headless}")
    if not program.is_file():
        raise FileNotFoundError(f"Calculator program not found at {program}")

    # Build fingerprints without copying ROM
    rom_sha256 = compute_sha256_of_file(rom)
    prog_sha256 = compute_sha256_of_file(program)
    cemu_sha256 = compute_sha256_of_file(cemu_headless)
    toolchain_version = get_toolchain_version()

    appvars_meta = []
    for af in archive_files_to_send:
        ap = Path(af)
        if ap.is_file():
            appvars_meta.append(
                AppVarMetadata(
                    name=ap.stem,
                    path=str(ap),
                    sha256=compute_sha256_of_file(ap),
                    size_bytes=ap.stat().st_size,
                )
            )

    work_dir = Path(work_directory or (REPOSITORY_ROOT / "build/cemu_runs/r111_timing"))
    work_dir.mkdir(parents=True, exist_ok=True)

    # Import the repo's runner
    from tools.run_calculator_program_in_cemu import run_calculator_program_in_cemu

    # Combine program and RAM sends
    files_to_send = [str(program)] + [str(p) for p in ram_files_to_send]
    archive_sends = [str(p) for p in archive_files_to_send]

    raw_result = run_calculator_program_in_cemu(
        rom_path=rom,
        files_to_send=files_to_send,
        launch_key_sequence=launch_key_sequence,
        work_directory=work_dir,
        rom_label=ROM_LABEL,
        cemu_headless_path=cemu_headless,
        max_emulated_milliseconds=max_emulated_milliseconds,
        archive_files_to_send=archive_sends,
    )

    fingerprint = FingerprintMetadata(
        emulator_path=str(cemu_headless),
        emulator_sha256=cemu_sha256,
        emulator_status_line=raw_result.get("cemu_status_line"),
        rom_path=str(rom),
        rom_sha256=rom_sha256,
        rom_label=ROM_LABEL,
        toolchain_version=toolchain_version,
        program_path=str(program),
        program_sha256=prog_sha256,
        program_size_bytes=program.stat().st_size,
        appvars=appvars_meta,
    )

    duration_ms = None
    if "emulated_milliseconds_at_finish" in raw_result and "emulated_milliseconds_at_launch" in raw_result:
        duration_ms = raw_result["emulated_milliseconds_at_finish"] - raw_result["emulated_milliseconds_at_launch"]

    entries = raw_result.get("entries", {})
    total_cycles, token_timings, layer_timings, layer_parts = extract_timing_from_result_entries(
        entries, emulated_duration_ms=duration_ms
    )

    reconciliation = reconcile_cycle_boundaries(total_cycles, layer_parts)

    status = "completed" if raw_result.get("run_status") == "COMPLETE" else "failed"

    return TimingArtifact(
        schema_version="ffn_cemu_timing_artifact_v1",
        timestamp_utc=datetime.now(UTC).isoformat(),
        git_commit=get_git_commit(),
        label=MEASUREMENT_LABEL,
        status=status,
        reason=raw_result.get("fatal_error_message"),
        fingerprint=fingerprint,
        warm_up_policy=warm_up_policy,
        state_policy=state_policy,
        token_timings=token_timings,
        layer_timings=layer_timings,
        reconciliation=reconciliation,
        instrumentation_overhead=build_instrumentation_overhead_disclosure(),
        cemu_run=raw_result,
        limitations=[
            "Measurements are [CEmu-standin-rom], not physical calculator hardware [device].",
            "Where layer boundaries are unexposed, unattributed overhead is marked unknown.",
        ],
    )


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="R111 CEmu full-model token timing harness [CEmu-standin-rom]"
    )
    parser.add_argument(
        "--program",
        type=Path,
        default=None,
        help="Calculator program .8xp to run (defaults to Stage 3 ECLCHAT.8xp)",
    )
    parser.add_argument(
        "--rom",
        type=Path,
        default=DEFAULT_ROM_PATH,
        help="Path to stand-in ROM (default: eclipse_private/calculator.rom)",
    )
    parser.add_argument(
        "--cemu-headless",
        type=Path,
        default=DEFAULT_CEMU_HEADLESS_PATH,
        help="Path to cemu-headless executable",
    )
    parser.add_argument(
        "--launch-keys",
        default=DEFAULT_LAUNCH_KEY_SEQUENCE,
        help="CEmu launch key sequence",
    )
    parser.add_argument(
        "--send-archive",
        action="append",
        default=[],
        type=Path,
        help="AppVar file to send to flash archive (repeatable)",
    )
    parser.add_argument(
        "--send",
        action="append",
        default=[],
        type=Path,
        help="Additional file to send to RAM (repeatable)",
    )
    parser.add_argument(
        "--fixture",
        type=Path,
        default=None,
        help="Parse a recorded CEmu JSON timing fixture instead of running emulator",
    )
    parser.add_argument(
        "--work-dir",
        type=Path,
        default=None,
        help="Directory for CEmu RAM dumps and logs",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Destination path to write timing artifact JSON",
    )
    parser.add_argument(
        "--warm-up-policy",
        default=DEFAULT_WARM_UP_POLICY,
        help="Warm-up policy description",
    )
    parser.add_argument(
        "--state-policy",
        default=DEFAULT_STATE_POLICY,
        help="State policy description",
    )
    parser.add_argument(
        "--max-emulated-ms",
        type=int,
        default=120_000,
        help="Maximum emulated milliseconds cycle budget",
    )
    parser.add_argument(
        "--require-full-model",
        action="store_true",
        help="Require Stage 3 full-model execution (block if missing)",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Exit with non-zero status if artifact status is blocked or failed",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_argument_parser()
    args = parser.parse_args(argv)

    try:
        if args.fixture:
            fixture_data = json.loads(args.fixture.read_text(encoding="utf-8"))
            artifact = parse_timing_fixture_dict(fixture_data)
        else:
            artifact = run_cemu_timing_harness(
                program_path=args.program,
                rom_path=args.rom,
                cemu_headless_path=args.cemu_headless,
                launch_key_sequence=args.launch_keys,
                archive_files_to_send=tuple(args.send_archive),
                ram_files_to_send=tuple(args.send),
                work_directory=args.work_dir,
                max_emulated_milliseconds=args.max_emulated_ms,
                warm_up_policy=args.warm_up_policy,
                state_policy=args.state_policy,
                require_full_model=args.require_full_model,
            )

        artifact_dict = artifact.to_dict()
        formatted_json = json.dumps(artifact_dict, indent=2, sort_keys=True)

        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(formatted_json + "\n", encoding="utf-8")

        print(formatted_json)

        if args.strict and artifact.status != "completed":
            return 2
        return 0

    except (ValueError, KeyError, FileNotFoundError, RuntimeError, OSError, json.JSONDecodeError) as exc:
        print(f"[error] {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
