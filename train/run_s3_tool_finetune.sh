#!/usr/bin/env bash
# Stage 3 tool-use fine-tune: teacher on the tool data, then student distillation, then the locked test set. Run on the Mac. [host]
#
#   ITERS=4000 train/run_s3_tool_finetune.sh
#
# Starts from the arithmetic-pivot checkpoints (teacher S3-T18b, student S3-T19b). ITERS is a starting guess for the 34.5k-row file at
# batch 16 (about 1.8 passes over the data), not a tuned value: watch the eval lines and stop early if the loss has flattened.
# After distillation, export the student to the integer model and score it with tools.eval_stage3_tool_testset (the last block below,
# printed rather than run, because the export step needs the checkpoint's metadata path).
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=.
PY=${PY:-.venv/bin/python}
ITERS=${ITERS:-4000}
DATA=${DATA:-datasets/stage3_tool_train/train_v1.jsonl}
TEACHER_IN=${TEACHER_IN:-build/S3-T18b/teacher_chat.pt}
STUDENT_IN=${STUDENT_IN:-build/S3-T19b/student_best.pt}
OUT=${OUT:-build/S3-T23}
EXP=${EXP:-experiments/S3_tool_finetune}
mkdir -p "$OUT" "$EXP"

$PY -m tools.verify_stage3_tool_testset --extra-data datasets/stage3_tool_train | tail -1
$PY -m tools.audit_stage3_tool_train_coverage | head -2
$PY -m tools.eval_stage3_tool_testset --gold-replay | head -3   # plumbing check, must say 1.0000 on feasible rows

echo "$(date -u +%FT%TZ) teacher start"
$PY -m train.finetune_stage3_teacher_chat \
  --pretrained-checkpoint "$TEACHER_IN" \
  --output-checkpoint "$OUT/teacher_tool.pt" \
  --experiment-dir "$EXP/teacher" \
  --train-data "$DATA" \
  --iterations "$ITERS" --eval-every 200
echo "$(date -u +%FT%TZ) teacher done; student start"
$PY -m train.distill_stage3_student \
  --warmstart-checkpoint "$STUDENT_IN" \
  --teacher-checkpoint "$OUT/teacher_tool.pt" \
  --output-checkpoint "$OUT/student_tool.pt" \
  --experiment-dir "$EXP/student" \
  --train-data "$DATA" \
  --iterations "$ITERS" --eval-every 200
echo "$(date -u +%FT%TZ) student done"

cat <<MSG
Next: export $OUT/student_tool.pt with compiler/export_stage3_integer_parameters.py --checkpoint $OUT/student_tool.pt, then
  python -m tools.eval_stage3_tool_testset --integer-model <export>.json <export>.bin --out $EXP/test_v4_report.json
Read the test set once per candidate. Select checkpoints on the training-side eval lines, not on test_v4.
MSG
