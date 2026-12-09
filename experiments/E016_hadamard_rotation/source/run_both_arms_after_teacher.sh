#!/usr/bin/env bash
# E016 driver: waits for the P4-T05 teacher, then trains the no-rotation and Hadamard arms with the budget in hypothesis.md.
# Host only (PyTorch MPS). Output: raw/*.jsonl (committed), checkpoints in build/E016 (not committed).
set -euo pipefail
cd "$(dirname "$0")/../../.."
teacher_log="build/P4-T05/run30k/log.jsonl"
teacher_checkpoint="build/P4-T05/run30k/teacher.pt"
while ! grep -q '"event": "done"' "$teacher_log" 2>/dev/null; do
  if ! pgrep -f train_stage2_teacher.py >/dev/null; then
    echo "teacher process gone without a done event; stopping (see build/P4-T05/run30k/stdout.txt)" >&2
    exit 1
  fi
  sleep 60
done
for rotation in none hadamard; do
  .venv/bin/python train/train_stage2_ternary_student.py \
    --teacher-checkpoint "$teacher_checkpoint" --rotation "$rotation" \
    --iterations 4000 --batch-size 32 --eval-every 1000 --seed 0 \
    --checkpoint "build/E016/$rotation/student.pt" \
    --log "experiments/E016_hadamard_rotation/raw/$rotation.jsonl"
done
touch build/E016/DONE
