# E019: Bonsai 8B (unpacked) vs Qwen3-8B weight forensics (host only)

Status: done. Labels: host measurement, no calculator numbers.
Hypothesis (committed before download): `hypothesis.md`.
Script: `tools/bonsai_forensics.py` (self-test passes). Fix applied: `for k in h.keys()` (safetensors `safe_open` is not iterable in the installed version).

Models: `prism-ml/Bonsai-8B-unpacked` and `Qwen/Qwen3-8B`, downloaded with `huggingface_hub` into `build/E019/` (gitignored). Both deleted after the run (about 30 GB).
Command:

    .venv/bin/python -I tools/bonsai_forensics.py --bonsai build/E019/bonsai8b --base build/E019/qwen3-8b --out experiments/E019_bonsai_weight_forensics/results

Outputs: `results/per_tensor.csv` (252 tensors), `results/summary_by_category.json`, two PNG plots.

## Results (size-weighted over 252 tensors)

| quantity | value |
| --- | --- |
| sign agreement, Bonsai vs base | 0.748 (per tensor 0.62 to 0.83; per category 0.73 to 0.79) |
| relative weight error, Bonsai | 1.16 |
| relative weight error, naive sign + mean-abs rounding | 0.61 |
| flip rate, weights with |w|/mean < 0.25 | about 0.45 |
| flip rate, weights with |w|/mean > 2 | about 0.01 to 0.05 |

## Predictions (hypothesis.md)
1. Overall sign agreement 0.70 to 0.76: HOLDS (0.748).
2. Bonsai further from the base weights than naive rounding: HOLDS (1.16 vs 0.61).
3. Flips concentrate on small weights (lowest bin > 2 x highest): HOLDS.
