"""Build the experiment-only profile source and restore the regular S2MIX source."""
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
CALCULATOR_SOURCE = ROOT / "calc/infer_stage2_mixed_forward/src/main.c"
PROFILE_SOURCE = ROOT / "experiments/E028_s2mix_operation_profile/source/profile_main.c"

def main() -> None:
    original_source = CALCULATOR_SOURCE.read_bytes()
    environment = os.environ.copy()
    environment["PATH"] = f"{ROOT / 'CEdev/bin'}:{environment.get('PATH', '')}"
    try:
        CALCULATOR_SOURCE.write_bytes(PROFILE_SOURCE.read_bytes())
        subprocess.run(["make", "-C", str(ROOT / "calc/infer_stage2_mixed_forward"), "clean"],
                       cwd=ROOT, env=environment, check=True)
        subprocess.run(["make", "-C", str(ROOT / "calc/infer_stage2_mixed_forward"),
                        "CFLAGS=-Wall -Wextra -Oz -DE028_PROFILE"], cwd=ROOT, env=environment, check=True)
    finally:
        CALCULATOR_SOURCE.write_bytes(original_source)

if __name__ == "__main__":
    main()
