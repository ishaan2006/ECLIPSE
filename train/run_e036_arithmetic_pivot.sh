#!/usr/bin/env bash
# E036: teacher fine-tune then student distillation on the arithmetic pivot training file. [host]
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=.
PY=.venv/bin/python
ITERS=${ITERS:-1500}
echo "$(date -u +%FT%TZ) teacher start"
$PY -m train.finetune_stage3_teacher_chat \
  --pretrained-checkpoint build/S3-T08/teacher_pretrained.pt \
  --output-checkpoint build/S3-T18b/teacher_chat.pt \
  --experiment-dir experiments/E036_arithmetic_pivot/teacher \
  --iterations "$ITERS" --eval-every 100
echo "$(date -u +%FT%TZ) teacher done; student start"
$PY -m train.distill_stage3_student \
  --teacher-checkpoint build/S3-T18b/teacher_chat.pt \
  --output-checkpoint build/S3-T19b/student_best.pt \
  --experiment-dir experiments/E036_arithmetic_pivot/student \
  --iterations "$ITERS" --eval-every 100
echo "$(date -u +%FT%TZ) student done"
