# E030 hypothesis: Stage 3 23.1M Llama teacher chat fine-tuning (`tok_v1`, PyTorch MPS, host)

Written and committed before running any E030 teacher chat fine-tuning (`ECLIPSE_AGENT.md` section 10.2).
Labels: `[host]` for PyTorch MPS training and held-out bot-token cross-entropy loss on `datasets/stage3_chat/eval/*_45tok.jsonl`.

## Question

Does fine-tuning the E029 SimpleStories-pretrained 23.1M Llama teacher (`build/S3-T08/teacher_pretrained.pt`) on the frozen Stage 3 chat corpus (`datasets/stage3_chat/train/chat_train_45tok.jsonl`, with loss masked strictly to bot turns and zero loss on injected `<calc>` result digits) substantially reduce held-out bot-token cross-entropy loss on the disjoint evaluation split?

## Predictions (falsifiable with numbers)

1. **Pre-finetune vs post-finetune held-out bot-token loss:** Fine-tuning reduces held-out bot-token cross-entropy loss by at least `1.50` nats compared to the zero-shot SimpleStories-pretrained teacher (`[host]`). **Falsified** if `bot_loss_before - bot_loss_after < 1.50` nats.
2. **Post-finetune held-out bot-token loss ceiling:** The fine-tuned teacher achieves held-out bot-token cross-entropy loss at most `1.50` nats across the 45 disjoint evaluation conversations (`[host]`). **Falsified** if `bot_loss_after > 1.50` nats.
3. **Free-running `<end>` termination:** At least `90%` (`>= 0.90`) of free-running greedy replies on the held-out evaluation set terminate cleanly with `<end>` within 45 tokens (`[host]`). **Falsified** if `<end>` rate is below `0.90`.
