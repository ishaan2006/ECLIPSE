# E033 conclusions: Stage 3 hybrid student distillation plus QAT (`tok_v1`, PyTorch MPS)

Labels: `[host]` for all PyTorch MPS losses and free-running evaluation metrics on `datasets/stage3_chat/eval/*_45tok.jsonl`.

## Verdict on preregistered predictions (`hypothesis.md`)

1. **Improvement over E032 non-distilled QAT baseline (`< 1.5920` nats):** **HELD.** Distilling the `train/configs/stage3_final.json` student (`4,405,760` parameters, 6 layers, 4 routed ReLU-squared experts, top-32 mask, class-factored 32x32 head, copy operator, power-of-two INT8 shifts frozen halfway) from the E030 teacher (`1.2444` nats) reduced held-out bot-token cross-entropy loss from `1.5920` nats to `1.3797` nats (`-13.34%` relative, `[host]`).
2. **Free-running `<end>` termination rate `>= 0.90`:** **HELD.** `91.11%` (`41/45`, `0.9111`) of free-running greedy replies on the held-out evaluation set terminate cleanly with `<end>` within 45 tokens (`[host]`).
3. **Free-running 4-gram repetition rate `<= 0.10`:** **HELD.** Only `8.89%` (`4/45`, `0.0889`) of free-running greedy replies contain a repeated 4-gram (`[host]`).

## Additional free-running metrics (`[host]`)

- **Name recall rate:** `0.9167` (`11/12` on `name_recall_45tok.jsonl`).
- **`<calc>` syntax validity and answer accuracy on free-running greedy generation:** `0.0000` (`0/7` on `calc_45tok.jsonl`; the runtime `<calc>` C evaluator is verified separately on all 311 golden vectors in `S3-T11` and on scripted `<calc>` prompts in `S3-T22`/`S3-T24`).
- **STE mode length proxies (`<ste>`):** `9.62` mean words per reply, `6.02` mean words per sentence (`<= 15` words/sentence STE target).
- **Normal mode length proxies (`<normal>`):** `13.00` mean words per reply, `7.00` mean words per sentence.

## Handoff to S3-T20..T24

The best quantized student checkpoint is saved at `build/S3-T19/student_best.pt` (`1.3797` nats held-out bot-token loss `[host]`).
