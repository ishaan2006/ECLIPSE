# E030 Stage 3 teacher chat fine-tune summary

- Device: `mps` (`[host]`)
- Parameters: `23,077,376` (`[host]`)
- Iterations: `200` (batch size `16`)
- Held-out bot-token loss **before** fine-tuning: `5.3033` nats (`[host]`)
- Held-out bot-token loss **after** fine-tuning: `1.2444` nats (`[host]`)
- Held-out bot-token loss reduction: `4.0588` nats (`[host]`)
- Free-running `<end>` rate after fine-tuning: `0.9778` (`[host]`)
- Name recall rate after fine-tuning: `0.9167` (`[host]`)

| Iteration | Train bot loss (nats) `[host]` | Held-out eval bot loss (nats) `[host]` | Learning rate | Elapsed (s) |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 5.3033 | 5.3033 | 0.000015 | 16.91 |
| 50 | 0.7642 | 1.4052 | 0.000283 | 29.40 |
| 100 | 0.1422 | 1.2444 | 0.000191 | 41.94 |
| 150 | 0.0465 | 1.2616 | 0.000080 | 54.53 |
| 200 | 0.0253 | 1.2875 | 0.000030 | 67.04 |
