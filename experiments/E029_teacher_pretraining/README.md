# E029: Stage 3 23.1M Llama-architecture teacher pretraining (`tok_v1`, PyTorch MPS)

Status: DONE (2026-11-12). Labels: `[host]`.

## Reproduce

```bash
.venv/bin/python train/train_stage3_teacher.py \
  --iterations 300 --batch-size 64 --eval-every 75 \
  --checkpoint build/S3-T08/teacher_pretrained.pt \
  --log build/S3-T08/train_log.jsonl \
  --experiment-dir experiments/E029_teacher_pretraining
.venv/bin/python experiments/E029_teacher_pretraining/analysis.py
```

## Artifacts
- `hypothesis.md`: committed before the run (`23dcb0f`).
- `configuration.json`: model hyperparameters and run summary (`23,077,376` parameters).
- `results.csv`: train and validation cross-entropy loss across evaluation checkpoints (`[host]`).
- `figures/loss_curve.svg`: loss curve plot (`[host]`).
- `summary.md` and `conclusions.md`: evaluation against preregistered predictions.
- Pretrained teacher checkpoint (gitignored): `build/S3-T08/teacher_pretrained.pt` (`2.4922` nats validation loss `[host]`).
