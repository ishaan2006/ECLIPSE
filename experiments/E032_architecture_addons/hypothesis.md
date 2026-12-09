# E032 hypothesis: Stage 3 add-ons and controls on the `hybrid` winner (PyTorch MPS, host)

Written and committed before running any E032 training or evaluation (`ECLIPSE_AGENT.md` section 10.2).
Labels: `[host]` for PyTorch MPS training and evaluation metrics; `[ESTIMATE]` (from E035 MLT INT8 measurements) for estimated per-token ticks.

## Question

Starting from the E031 winner (`hybrid`: 5 minGRU layers + 1 causal self-attention layer at index 3, width 256, 4 routed ReLU-squared experts of 256 hidden units, hard top-32 activation mask, class-factored 32x32 output head, QAT with power-of-two shift scales, baseline bot-token loss `1.696108` nats), which individual add-ons improve held-out bot-token cross-entropy loss by at least 1.0% (or reduce estimated per-token ticks with at most 0.5% loss increase), and what is the measured quality cost of the class-factored head (`dense_head_control`) and the top-32 activation mask (`unmasked_control`)?

## Add-ons and controls tested one at a time (greedy cumulative acceptance per `docs/STAGE3_RUNBOOK.md` S3-T17)

1. `addon_copy_operator`: weight-free context-occurrence copy gate over prompt/context tokens.
2. `addon_per_layer_embeddings`: per-layer token embedding table (`1024 x 32` + projection) vs baseline 4 routed experts.
3. `addon_shared_anchor_64`: 64 always-on anchor hidden units + 192 routed hidden units per expert (same 256 active hidden width, smaller stored expert table).
4. `addon_attn_layer_last`: move the single causal self-attention layer from index 3 to the final layer (index 5).
5. `control_dense_head`: replace the 32x32 class-factored output head with a dense `256 -> 1024` INT8 output head.
6. `control_unmasked`: disable the hard top-32 MLP activation mask (`top_k_mask=256`). If `control_unmasked` improves bot-token loss by more than 5.0%, also test `top_48` and `top_64` (`docs/STAGE3_RUNBOOK.md` S3-T17 / context risk 10).

## Predictions (falsifiable with numbers)

1. **Add-on acceptance:** At least one of `addon_shared_anchor_64` or `addon_attn_layer_last` improves held-out bot-token loss by at least 1.0% relative over the `hybrid` baseline (`<= 1.6791` nats). **Falsified** if none of the four add-ons reaches a 1.0% relative bot-token loss improvement (or speed improvement at <=0.5% loss).
2. **Class-factored head control (`control_dense_head`):** The class-factored 32x32 head stays within 3.0% bot-token loss of the dense 1,024-row head while cutting output-head MACs by 16x (saving ~73,500 estimated 32kHz ticks per token). **Falsified** if `control_dense_head` improves bot-token loss by more than 3.0%.
3. **Top-32 mask control (`control_unmasked`):** The hard top-32 activation mask costs less than 5.0% in held-out bot-token loss compared to the unmasked control (`control_unmasked` loss is not more than 5.0% below the masked winner). **Falsified** if `control_unmasked` improves bot-token loss by more than 5.0% (which triggers the `top-48` / `top-64` fallback).
