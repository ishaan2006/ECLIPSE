# E029 hypothesis: Stage 3 22M Llama-architecture teacher pretraining on SimpleStories (`tok_v1`, PyTorch MPS, host)

Written and committed before running any E029 throughput probe or training (`ECLIPSE_AGENT.md` section 10.2).
Labels: `[host]` for PyTorch MPS training throughput and validation loss on `datasets/stage3_tok_v1/valid_tokens_uint16.bin`.

## Question

Can a ~22M-parameter full-precision Llama-architecture teacher (`dim=512`, `n_layers=8`, `n_heads=8`, `n_kv_heads=2`, `hidden_dim=1408`, `vocab_size=1024`, `max_seq_len=128`, tied embeddings) pretrain cleanly on `tok_v1`-encoded SimpleStories on Apple M4 MPS and reduce validation cross-entropy loss below 3.20 nats within the budgeted run?

## Predictions (falsifiable with numbers)

1. **Parameter count:** The teacher architecture has between `20,000,000` and `30,000,000` trainable parameters (`[host]`). **Falsified** if parameter count falls outside `[20M, 30M]`.
2. **Convergence:** Validation cross-entropy loss on fixed 128-token windows from `datasets/stage3_tok_v1/valid_tokens_uint16.bin` decreases monotonically across evaluation checkpoints and reaches at most `3.20` nats (`[host]`). **Falsified** if final validation loss is above `3.20` nats.
3. **Improvement over random initialization:** Final validation loss is at least `3.50` nats lower than step-0 random-initialization validation loss (~`6.93` nats for vocab 1,024). **Falsified** if total validation loss reduction is less than `3.50` nats.
