# S3-T20 integer reference verification

Prior exploratory outputs in the interrupted session were poor; no passing quality gate was established.
This preregistration covers the next corrected implementation and the full 45-conversation frozen evaluation.

Hypothesis: matching the trained operation order (especially selecting top-32 before activation saturation),
retaining the residual stream range, and subtracting the attention maximum before limiting LUT deltas will yield
integer bot-token loss at most 1.05 times the same checkpoint's freshly measured QAT loss.
Falsification: relative loss increase greater than 0.05 on the entire frozen 45-conversation evaluation set.
Report T17 and T19 separately, record checkpoint hashes, and never replace the frozen tokenizer or eval data.
Golden-vector reproducibility requires identical integer tokens/logit hashes on repeated execution.
No device or emulator result is implied by this host quality comparison.
# S3-T20 integer-reference hypothesis

## Hypothesis

Starting from the frozen S3-T19 QAT checkpoint, exporting its frozen power-of-two INT8 linear weights and running the model with the committed integer operation semantics will produce readable greedy replies and bot-token cross-entropy no more than 5% above the frozen QAT model on the same held-out rows.

## Falsifying numbers

- Falsify the loss prediction if `integer_loss / qat_loss > 1.05` on the exact same examples and loss mask.
- Falsify the readable-output prediction if any fixed golden prompt produces an empty reply, invalid token IDs, or a reply consisting only of control tokens before `<end>`/the 45-token cap.

## Procedure

1. Freeze the export contract and quantization arithmetic before evaluating prompts.
2. Compare the exported integer reference and QAT checkpoint on identical held-out bot-token targets.
3. Record deterministic greedy tokens and per-position FNV-1a logit hashes under `golden/stage3/`.

All measurements are `[host]` or `[host-int]`; no calculator result is claimed.
