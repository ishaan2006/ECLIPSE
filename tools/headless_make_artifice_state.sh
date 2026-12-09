#!/usr/bin/env bash
# Boot the OS 5.8.2 ROM in headless CEmu, send arTIfiCE v2.1 to RAM, run it from the prgm menu,
# take a screenshot, and save a state that the headless build can load with --state.
# Run from anywhere on the Mac:  bash ~/TIG1/tools/headless_make_artifice_state.sh
set -euo pipefail
cd "$(dirname "$0")/.."
ROM="$PWD/eclipse_private/calculator.rom"
FILE="$PWD/third_party/artifice_v2.1/arTIfiCE_v2.1.8xp"
HEADLESS="$PWD/third_party/CEmu/tests/autotester/cemu-headless"
STATE="$PWD/eclipse_private/cemu_state_headless_artifice.ce"
SHOT="$PWD/build/cemu_runs/artifice_after_run.bmp"
mkdir -p "$PWD/build/cemu_runs"
{
  echo "run 3000"
  echo "send-file ram $FILE"
  echo "run 1000"
  echo "keys prgm,delay:300,enter,delay:300,enter,delay:3000"
  echo "run 5000"
  echo "screenshot $SHOT"
  echo "save-state $STATE"
  echo "quit"
} | "$HEADLESS" --rom "$ROM"
echo "screenshot: $SHOT"
echo "state:      $STATE"
