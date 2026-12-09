# E033: Stage 3 hybrid student distillation plus QAT (`tok_v1`, PyTorch MPS)

Status: DONE (2026-11-12). Labels: `[host]`.

## Reproduce

```bash
.venv/bin/python -m train.distill_stage3_student \
  --iterations 300 --batch-size 16 --eval-every 60 \
  --student-config train/configs/stage3_final.json \
  --warmstart-checkpoint build/S3-T17/winner_checkpoint.pt \
  --teacher-checkpoint build/S3-T18/teacher_chat.pt \
  --output-checkpoint build/S3-T19/student_best.pt \
  --experiment-dir experiments/E033_student_distillation
.venv/bin/python experiments/E033_student_distillation/analysis.py
```

## Artifacts
- `hypothesis.md`: committed before the run (`3345a6d`).
- `configuration.json`: student config, hyperparameters, and full evaluation metrics (`[host]`).
- `results.csv`: distillation loss curve (total, CE, KL, held-out bot loss, story validation loss) (`[host]`).
- `summary.md` and `conclusions.md`: evaluation against preregistered predictions.
- Distilled QAT student checkpoint (gitignored): `build/S3-T19/student_best.pt` (`1.3797` nats held-out bot-token loss `[host]`).
