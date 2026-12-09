# E032 conclusions: Stage 3 add-ons and controls on the `hybrid` winner (`[host]` / `[ESTIMATE]`)

| Variant | Kept | Params `[host]` | Est. ticks/token `[ESTIMATE]` | Bot-token loss (nats) `[host]` | Story val loss (nats) `[host]` | Name recall `[host]` | `<end>` rate `[host]` | 4-gram rep rate `[host]` |
| --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `baseline_hybrid` | yes | 4,405,504 | 107,040.2 | 1.6961 | 4.1286 | 0.9167 | 0.8889 | 0.1111 |
| `addon_copy_operator` | **yes** | 4,405,760 | 107,040.2 | **1.5920** | 4.0999 | 0.9167 | 0.9778 | 0.0222 |
| `addon_per_layer_embeddings` | no | 4,651,520 | 107,040.2 | 1.5796 | 4.0941 | 0.9167 | 0.8667 | 0.0889 |
| `addon_shared_anchor_64` | no | 3,815,936 | 107,040.2 | 1.7247 | 4.2170 | 0.9167 | 0.9556 | 0.0667 |
| `addon_attn_layer_last` | no | 4,405,760 | 107,040.2 | 1.5919 | 4.1004 | 0.9167 | 1.0000 | 0.0000 |
| `control_dense_head` | no | 4,397,568 | 128,850.2 | 1.6432 | 4.0974 | 0.9167 | 0.9333 | 0.0667 |
| `control_unmasked` | no | 4,405,760 | 137,574.2 | 1.8073 | 4.0968 | 0.9167 | 1.0000 | 0.0000 |

## Hypothesis evaluation

1. **Prediction 1 (at least one of `addon_shared_anchor_64` or `addon_attn_layer_last` improves bot-token loss by >=1.0% over baseline `<= 1.6791` nats): FALSIFIED as stated (the gain came from `addon_copy_operator` instead).**
   - `addon_copy_operator` reduced held-out bot-token loss from `1.696108` to `1.592030` nats (**-6.14% relative improvement**, well above the 1.0% threshold) while raising `<end>` completion from `88.89%` to `97.78%` and cutting 4-gram repetition from `11.11%` to `2.22%`. It is **kept**.
   - On top of `addon_copy_operator` (`1.592030` nats), `addon_per_layer_embeddings` (`1.579565` nats, -0.78% relative) and `addon_attn_layer_last` (`1.591856` nats, -0.01% relative) both fell short of the 1.0% incremental threshold, and `addon_shared_anchor_64` increased loss to `1.724679` nats (+8.33%). All three are **rejected** per the runbook's >=1.0% rule.
2. **Prediction 2 (`control_dense_head` within 3.0% of class-factored head while costing more ticks): HOLDS.**
   - `control_dense_head` achieved `1.643191` nats vs `1.592030` nats for the class-factored head (the class-factored head actually generalized better at 250 steps while saving `21,810` estimated 32kHz ticks per token).
3. **Prediction 3 (`control_unmasked` does not beat top-32 mask by >5.0%): HOLDS.**
   - `control_unmasked` (`top_k_mask=256`) had worse held-out bot-token loss (`1.807298` nats vs `1.592030` nats with the top-32 mask) while costing `30,534` more estimated ticks per token. Thus the top-32 activation mask regularizes the routed experts at this dataset scale and no fallback to `top-48` or `top-64` is needed.

## Final selected Stage 3 architecture (`train/configs/stage3_final.json`)

- **Architecture:** `hybrid_recurrent_attention_moe` (`addon_copy_operator` on `hybrid`: 5 minGRU layers + 1 causal self-attention layer at index 3, width 256, 4 routed ReLU-squared experts of 256 hidden units per layer, hard top-32 activation mask, class-factored 32x32 output head, and context-occurrence copy operator).
- **Checkpoint:** `build/S3-T17/winner_checkpoint.pt` (ready for pipeline-first `S3-T20`..`S3-T24` and `S3-T19` distillation).
