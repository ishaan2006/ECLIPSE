# E016: Hadamard rotation on vs off for the ternary g128 student

Status: DONE (2026-11-10). Labels: [host-MPS]. Winner: no rotation (lower validation loss by 0.023 nats).

Reproduce (both arms, then the decision):
```
.venv/bin/python train/train_stage2_ternary_student.py --teacher-checkpoint build/P4-T05/run30k/teacher.pt \
  --rotation none --iterations 4000 --eval-every 1000 --checkpoint build/E016/none/student.pt \
  --log experiments/E016_hadamard_rotation/raw/none.jsonl
.venv/bin/python train/train_stage2_ternary_student.py --teacher-checkpoint build/P4-T05/run30k/teacher.pt \
  --rotation hadamard --iterations 4000 --eval-every 1000 --checkpoint build/E016/hadamard/student.pt \
  --log experiments/E016_hadamard_rotation/raw/hadamard.jsonl
```
The driver that ran both arms: source/run_both_arms_after_teacher.sh. Hypothesis: hypothesis.md. Results: results.csv, conclusions.md.
Tests: tests/test_ternary_student_hadamard_identity.py (rotation identity in float64 and layer checks).
