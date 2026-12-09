# E029 conclusions: Stage 3 teacher pretraining on SimpleStories (`tok_v1`, PyTorch MPS)

Labels: `[host]` for all PyTorch MPS parameter counts, throughput, and SimpleStories validation cross-entropy losses.

## Verdict on preregistered predictions (`hypothesis.md`)

1. **Parameter count in `[20M, 30M]`:** **HELD.** The 8-layer Llama-style teacher (`dim=512, n_layers=8, n_heads=8, n_kv_heads=2, hidden_dim=1408, vocab_size=1024, max_seq_len=128`, tied embeddings) has `23,077,376` trainable parameters (`[host]`).
2. **Monotonic convergence to validation loss `<= 3.20` nats:** **HELD.** Fixed-seed validation cross-entropy loss on `datasets/stage3_tok_v1/valid_tokens_uint16.bin` decreased monotonically across all checkpoints: `7.0195` (step 0) -> `2.9575` (step 150) -> `2.6263` (step 225) -> `2.4922` nats (step 300) (`[host]`).
3. **Total validation loss reduction `>= 3.50` nats from initialization:** **HELD.** Validation loss decreased by `7.0195 - 2.4922 = 4.5273` nats (`>= 3.50` nats, `[host]`).

## Handoff to S3-T18

The best checkpoint is saved at `build/S3-T08/teacher_pretrained.pt` (`2.4922` nats validation loss `[host]`) and serves as the initialization for `S3-T18` (E030 teacher chat fine-tune).
