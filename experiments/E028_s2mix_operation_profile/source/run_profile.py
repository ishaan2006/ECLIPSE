"""Run the experiment-only S2MIX profile binary once in [CEmu-standin-rom]."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXPERIMENT = ROOT / "experiments/E028_s2mix_operation_profile"
PROGRAM = ROOT / "calc/infer_stage2_mixed_forward/bin/S2MIX.8xp"
ARCHIVE = ROOT / "build/P4-T11.5.3"
ROM = ROOT / "eclipse_private/calculator.rom"


def main() -> None:
    sys.path.insert(0, str(ROOT))
    from tools.run_calculator_program_in_cemu import run_calculator_program_in_cemu

    result = run_calculator_program_in_cemu(
        ROM,
        [PROGRAM],
        "prgm,delay:300,down,delay:300,enter,delay:300,enter",
        work_directory=EXPERIMENT / "work",
        rom_label="CEmu-standin-rom",
        max_emulated_milliseconds=7_200_000,
        archive_files_to_send=sorted(ARCHIVE.glob("*.8xv")),
    )
    (EXPERIMENT / "raw").mkdir(parents=True, exist_ok=True)
    (EXPERIMENT / "raw/profile_run.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, indent=2, sort_keys=True))
    if result["run_status"] != "COMPLETE":
        raise RuntimeError(f"profile program did not complete: {result['run_status']}")
    if result["entries"].get("hash_mism") != 0 or result["entries"].get("token_mism") != 0:
        raise RuntimeError("profile variant failed the position-0 golden check")


if __name__ == "__main__":
    main()
