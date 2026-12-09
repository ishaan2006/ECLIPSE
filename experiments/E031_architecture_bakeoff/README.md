# E031: Stage 3 architecture bake-off (`pure_attention` vs `hybrid` vs `pure_recurrent`)

## Question

Which Stage 3 sequence architecture (`pure_attention`, `hybrid` with 5 minGRU + 1 causal attention layer, or `pure_recurrent` with 6 minGRU layers) achieves the lowest held-out bot-token cross-entropy loss at equalized estimated calculator cost per token while keeping held-out name/number recall within 10 percentage points of the best arm?

## Setup

- **Tokenizer:** `datasets/stage3_tok_v1/tok_v1.model` (1,024 tokens, including 7 special tokens `<user>`, `<bot>`, `<end>`, `<calc>`, `</calc>`, `<ste>`, `<normal>`).
- **Training data:** 50% SimpleStories windows (`datasets/stage3_tok_v1/train_tokens_uint16.bin`) and 50% Stage 3 chat windows (`datasets/stage3_chat/train/chat_train_45tok.jsonl`) with loss masked to bot turns and zero loss on injected `<calc>` result digits.
- **Held-out evaluation data:** `datasets/stage3_chat/eval/{general_45tok,name_recall_45tok,calc_45tok}.jsonl` and `datasets/stage3_tok_v1/valid_tokens_uint16.bin`.
- **Shared model components:** Width 256, 6 layers, 4 routed ReLU-squared experts per layer (hidden 256), hard top-32 activation mask active during training and evaluation, class-factored 32x32 output head, and QAT with power-of-two shift scales frozen halfway through training.

## Reproduction

```bash
PYTHONPATH=. .venv/bin/python -m train.run_e031_bakeoff --iterations 250 --batch-size 16
PYTHONPATH=. .venv/bin/python experiments/E031_architecture_bakeoff/analysis.py
```

## Status

Completed (`results.csv`, `configuration.json`, `summary.md`, `conclusions.md`).
