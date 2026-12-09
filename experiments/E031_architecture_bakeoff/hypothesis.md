# E031 hypothesis: Stage 3 architecture bake-off (pure attention vs hybrid vs pure recurrent, PyTorch MPS, host)

Written and committed before running any E031 training or evaluation (`ECLIPSE_AGENT.md` section 10.2).
Labels: `[host]` for PyTorch MPS training and evaluation metrics; `[CEmu-standin-rom]` (ESTIMATE from E035/E010 measured kernel tables) for estimated per-token ticks.

## Question

At equal estimated calculator ticks per token (under the E035 MLT INT8 kernel decision) and equal training token budget on `tok_v1` (SimpleStories + frozen chat corpus with bot-turn loss masking and zero loss on `<calc>` result tokens), which Stage 3 sequence architecture achieves the lowest held-out bot-token cross-entropy loss while retaining name-recall accuracy within 10 percentage points of the best arm:
- Arm (a) `pure_attention`: all causal self-attention layers (128-token window, KV dim 64) + routed ReLU-squared expert MLP with top-32 activation mask + class-factored 32x32 output head.
- Arm (b) `hybrid`: recurrent minGRU layers plus 1 causal self-attention layer + routed ReLU-squared expert MLP with top-32 activation mask + class-factored 32x32 output head.
- Arm (c) `pure_recurrent`: all minGRU layers + routed ReLU-squared expert MLP with top-32 activation mask + class-factored 32x32 output head.

## Cost equalization (from E035 / E010 `[CEmu-standin-rom]` MLT INT8 measurements)

Under the E035 decision ("MLT INT8 plus the fallback model"), a 256x256 INT8 MLT projection costs 5,816 Timer-2 32kHz ticks, and a 256x64 projection costs ~1,454 ticks (`5816 / 4`).
- One minGRU recurrent block (gate 256x256 + candidate 256x256) + 1 active expert (up 256x256 + down 256x256 with top-32 active columns) costs ~18,175 ticks per layer.
- One attention block (Q 256x64, K 256x64, V 256x64, O 64x256 + KV dot/weighted sum over 64-token mean window) + 1 active expert costs ~15,260 ticks per layer at short positions and ~18,900 ticks at full 128-token window.
- At 6 layers, width 256, 4 experts, top-32 mask, and 32x32 class-factored head (the E035 fallback scale), all three arms lie within 5% of ~112,000 Timer-2 32kHz ticks per token (~110k-115k ticks before active-column skipping on down-projection, or ~82k ticks with active-column skipping).

## Predictions (falsifiable with numbers)

1. **Bot-token loss:** Arm (b) `hybrid` achieves a held-out bot-token cross-entropy loss at least 1% lower than `pure_recurrent`, or within 2% of `pure_attention` at lower estimated full-window cycle/tick cost. **Falsified** if `hybrid` bot-token loss is more than 2% worse than `pure_attention` and not at least 1% better than `pure_recurrent`.
2. **Name recall:** Arms with at least one attention layer (`pure_attention` and `hybrid`) exceed `pure_recurrent` on held-out multi-turn name/number recall accuracy by at least 8 percentage points. **Falsified** if `pure_recurrent` name recall is within 8 percentage points of (or beats) both attention-containing arms.
3. **Stopping behaviour (`<end>` rate):** With the top-32 activation mask active during training from step 0, all three arms emit `<end>` within 45 generated tokens on at least 70% of held-out evaluation prompts. **Falsified** if any arm's `<end>` completion rate within 45 tokens is below 70%.

## Winner selection rule (from `docs/STAGE3_RUNBOOK.md` S3-T16)

- Lowest held-out bot-token loss wins.
- If two arms are within 2% relative bot-token loss, prefer the arm with fewer estimated cycles/ticks per token.
- Constraint: the winner's held-out name recall must be no more than 10 percentage points below the best arm's name recall; otherwise take the next arm.
