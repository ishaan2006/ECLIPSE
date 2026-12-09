# E029 Stage 3 teacher pretraining summary

- Device: `mps` (`[host]`)
- Parameters: `23,077,376` (`dim=512, n_layers=8, n_heads=8, n_kv_heads=2, hidden_dim=1408, vocab_size=1024, max_seq_len=128`)
- Iterations: `300` (batch size `64`, `2,457,600` tokens total)
- Initial validation loss: `7.0195` nats (`[host]`)
- Final validation loss: `2.4922` nats (`[host]`)
- Best validation loss: `2.4922` nats (`[host]`)

| Iteration | Tokens seen | Train batch loss (nats) `[host]` | Validation loss (nats) `[host]` | Learning rate |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 0 | 7.0195 | 7.0195 | 0.000010 |
| 150 | 1,228,800 | 2.9361 | 2.9575 | 0.000996 |
| 225 | 1,843,200 | 2.6057 | 2.6263 | 0.000305 |
| 300 | 2,457,600 | 2.5107 | 2.4922 | 0.000100 |
