# E032 Stage 3 add-ons and controls summary

- Device: `mps` (`[host]`)
- Iterations per variant: `250` (batch size `16`, seed `20261112`)
- Final selected variant: **`addon_copy_operator`**

| Variant | Kept | Params `[host]` | Est. ticks/token `[ESTIMATE]` | Bot-token loss (nats) `[host]` | Story val loss (nats) `[host]` | Name recall `[host]` | `<end>` rate `[host]` |
| --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `baseline_hybrid` | yes | 4,405,504 | 107,040.2 | 1.6961 | 4.1286 | 0.917 | 0.889 |
| `addon_copy_operator` | yes | 4,405,760 | 107,040.2 | 1.5920 | 4.0999 | 0.917 | 0.978 |
| `addon_per_layer_embeddings` | no | 4,651,520 | 107,040.2 | 1.5796 | 4.0941 | 0.917 | 0.867 |
| `addon_shared_anchor_64` | no | 3,815,936 | 107,040.2 | 1.7247 | 4.2170 | 0.917 | 0.956 |
| `addon_attn_layer_last` | no | 4,405,760 | 107,040.2 | 1.5919 | 4.1004 | 0.917 | 1.000 |
| `control_dense_head` | no | 4,397,568 | 128,850.2 | 1.6432 | 4.0974 | 0.917 | 0.933 |
| `control_unmasked` | no | 4,405,760 | 137,574.2 | 1.8073 | 4.0968 | 0.917 | 1.000 |
