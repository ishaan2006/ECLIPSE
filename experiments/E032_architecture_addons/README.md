# E032: Stage 3 add-ons and controls on the `hybrid` winner

## Question

Which individual add-ons (`addon_copy_operator`, `addon_per_layer_embeddings`, `addon_shared_anchor_64`, `addon_attn_layer_last`) improve the E031 `hybrid` winner's held-out bot-token loss by at least 1.0% (or reduce estimated per-token ticks with at most 0.5% loss), and what is the quality impact of the class-factored 32x32 head (`control_dense_head`) and hard top-32 activation mask (`control_unmasked`)?

## Reproduction

```bash
PYTHONPATH=. .venv/bin/python -m train.run_e032_addons --iterations 250 --batch-size 16
PYTHONPATH=. .venv/bin/python experiments/E032_architecture_addons/analysis.py
```

## Outputs

- `train/configs/stage3_final.json`: Final selected Stage 3 architecture configuration.
- `build/S3-T17/winner_checkpoint.pt`: Quantized checkpoint of the winning variant for pipeline-first integer reference and CEmu verification (`S3-T20` to `S3-T24`).
- `results.csv`, `configuration.json`, `summary.md`, `conclusions.md`.
