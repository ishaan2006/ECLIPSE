#!/usr/bin/env bash
# E017 and E018 driver: waits for the E016 driver to finish (build/E016/DONE), then runs the new arms.
# Host only (PyTorch MPS). Arm (c) of E017 and arm (a) of E018 are raw/none.jsonl from E016.
set -euo pipefail
cd "$(dirname "$0")/../../.."
while [ ! -f build/E016/DONE ]; do
  if ! pgrep -f "[r]un_both_arms_after_teacher" >/dev/null; then
    echo "E016 driver gone without DONE; stopping" >&2
    exit 1
  fi
  sleep 60
done
teacher="build/P4-T05/run30k/teacher.pt"
student_script="train/train_stage2_ternary_student.py"
.venv/bin/python "$student_script" --teacher-checkpoint "$teacher" --rotation none --iterations 0 \
  --checkpoint build/E017/ptq/student.pt --log experiments/E017_init_and_quantization_arms/raw/ptq_arm_a.jsonl
.venv/bin/python "$student_script" --teacher-checkpoint "$teacher" --rotation none --iterations 4000 \
  --initialization random --loss cross_entropy --peak-learning-rate 1e-3 --minimum-learning-rate 1e-4 \
  --checkpoint build/E017/random_init/student.pt --log experiments/E017_init_and_quantization_arms/raw/random_init_arm_b.jsonl
.venv/bin/python "$student_script" --teacher-checkpoint "$teacher" --rotation none --iterations 4000 \
  --quantizer md_tanh \
  --checkpoint build/E018/md_tanh/student.pt --log experiments/E018_ste_vs_mirror_descent/raw/md_tanh.jsonl
touch build/E017_E018_DONE
