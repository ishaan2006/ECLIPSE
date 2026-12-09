# E030 conclusions: Stage 3 teacher chat fine-tuning (`tok_v1`, PyTorch MPS)

Labels: `[host]` for all PyTorch MPS losses and free-running evaluation metrics on `datasets/stage3_chat/eval/*_45tok.jsonl`.

## Verdict on preregistered predictions (`hypothesis.md`)

1. **Held-out bot-token loss reduction `>= 1.50` nats:** **HELD.** Held-out bot-token cross-entropy loss across the 45 disjoint evaluation conversations decreased from `5.3033` nats (zero-shot SimpleStories teacher) to `1.2444` nats after fine-tuning, a reduction of `4.0588` nats (`>= 1.50` nats, `[host]`).
2. **Post-finetune held-out bot-token loss `<= 1.50` nats:** **HELD.** Final held-out bot-token loss is `1.2444` nats (`<= 1.50` nats, `[host]`).
3. **Free-running `<end>` termination rate `>= 0.90`:** **HELD.** Free-running `<end>` termination rate within 45 tokens rose from `0.0000` (before fine-tuning) to `0.9778` (`44/45` replies, `[host]`), 4-gram repetition dropped from `0.6444` to `0.0889`, and name recall rose from `0.7500` to `0.9167` (`[host]`).

## Handoff to S3-T19

The chat-fine-tuned teacher checkpoint is saved at `build/S3-T18/teacher_chat.pt` (`1.2444` nats held-out bot-token loss `[host]`) and serves as the distillation teacher for `S3-T19` (`E033` student distillation plus QAT).
