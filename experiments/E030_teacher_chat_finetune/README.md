# E030: Stage 3 23.1M Llama teacher chat fine-tune (`tok_v1`, PyTorch MPS)

Status: DONE (2026-11-12). Labels: `[host]`.

## Reproduce

```bash
.venv/bin/python -m train.finetune_stage3_teacher_chat \
  --iterations 200 --batch-size 16 --eval-every 50 \
  --pretrained-checkpoint build/S3-T08/teacher_pretrained.pt \
  --output-checkpoint build/S3-T18/teacher_chat.pt \
  --experiment-dir experiments/E030_teacher_chat_finetune
.venv/bin/python experiments/E030_teacher_chat_finetune/analysis.py
```

## Artifacts
- `hypothesis.md`: committed before the run (`dafcb3b`).
- `configuration.json`: hyperparameters, evaluation metrics before and after fine-tuning (`[host]`).
- `results.csv`: train and held-out bot-token cross-entropy loss across checkpoints (`[host]`).
- `summary.md` and `conclusions.md`: evaluation against preregistered predictions.
- Fine-tuned teacher checkpoint (gitignored): `build/S3-T18/teacher_chat.pt` (`1.2444` nats held-out bot-token loss `[host]`).
