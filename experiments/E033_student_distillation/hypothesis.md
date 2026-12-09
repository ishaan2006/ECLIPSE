# E033 hypothesis: Stage 3 hybrid student distillation plus QAT (`tok_v1`, PyTorch MPS, host)

Written and committed before running any E033 student distillation (`ECLIPSE_AGENT.md` section 10.2).
Labels: `[host]` for PyTorch MPS distillation, held-out bot-token cross-entropy loss, and free-running evaluation metrics on `datasets/stage3_chat/eval/*_45tok.jsonl`.

## Question

Does distilling the `train/configs/stage3_final.json` quantized hybrid recurrent-attention student (`Stage3LanguageModel`, 6 layers, 4 experts, top-32 ReLU-squared mask, class-factored 32x32 head, copy operator, power-of-two INT8 shifts) from the E030 chat-fine-tuned Llama teacher (`build/S3-T18/teacher_chat.pt`) improve held-out bot-token loss over the E032 non-distilled QAT baseline (`1.5920` nats) while preserving high free-running `<end>` completion and low repetition?

## Predictions (falsifiable with numbers)

1. **Improvement over E032 non-distilled QAT baseline:** The distilled QAT student achieves held-out bot-token cross-entropy loss below `1.5920` nats (`[host]`). **Falsified** if best held-out bot-token loss is `>= 1.5920` nats.
2. **Free-running `<end>` termination:** At least `90%` (`>= 0.90`) of free-running greedy replies on the 45 held-out evaluation conversations terminate with `<end>` within 45 tokens (`[host]`). **Falsified** if `<end>` rate is below `0.90`.
3. **Low 4-gram repetition:** At most `10%` (`<= 0.10`) of free-running greedy replies on the held-out evaluation set contain a repeated 4-gram (`[host]`). **Falsified** if 4-gram repetition rate exceeds `0.10`.
