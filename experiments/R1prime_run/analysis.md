# R1′ analysis: what the F96 injection-parity differences are

Source of counts: `experiments/R1prime_run/taxonomy_counts.json`, produced by
`experiments/R1prime_run/source/injection_difference_taxonomy.py` from the F96 comparison
(`tools/f96_injection_parity.py`, report at `experiments/R1prime_injection_parity/parity.md`).

Reproduce:

```
.venv/bin/python experiments/R1prime_run/source/injection_difference_taxonomy.py \
    datasets/stage3_chat/train/chat_train_45tok.jsonl --output experiments/R1prime_run/taxonomy_counts.json
```

Inputs: the ignored training snapshot `datasets/stage3_chat/train/chat_train_45tok.jsonl` (2,657 rows) and
`datasets/stage3_tok_v1/tok_v1.model`. No selection split, probe split or 150-row eval file was read.
All numbers below are `[host-int]` (tokenizer arithmetic, no model run).

## 1. Headline

- Every one of the 2,627 aligned difference records is a training-only token with ID **929**.
- There are **zero** `differs` records and **zero** `only_runtime` records.
- Removing exactly those 2,627 training tokens makes all 2,657 rows identical to the runtime-style stream
  `[host-int]`.
- Token totals: training 112,751, runtime-style 110,124, difference 2,627 `[host-int]`
  (20,722 vs 18,095 tokens with ID 929; 20,722 − 18,095 = 2,627).

## 2. Difference taxonomy

| Class | What it is | Records | Rows | Share of records |
|---|---|---:|---:|---:|
| A. Leading-space piece before a result (training side keeps it) | Training encodes each `<calc>` result span with its own `processor.encode(...)`, so the standalone result gets SentencePiece's dummy-prefix piece 929 first. Runtime drops it (`encode_calc_result_tokens`, R1). | 2,627 | 2,599 | 100% |
| B. Token-ID substitution (`differs`) | Same position, different ID | 0 | 0 | 0% |
| C. Runtime-only token (`only_runtime`) | Token present only in the runtime stream | 0 | 0 | 0% |
| D. Spacing or other punctuation | Any other mismatch | 0 | 0 | 0% |
| E. ERR results (no 929 in either stream) | 74 `ERR` spans; no difference | 0 | 58 rows (all spans ERR) match exactly | — |

Class A is the same mismatch seen from both sides: the runtime stream is the 929-stripped side and the
training stream is the 929-kept side. Its placement is fixed by construction: the 929 sits at the first
position of a result span, immediately after `</calc>`, and is loss-masked (result tokens have `loss_mask = 0`).

Result spans `[host-int]`:

| Result shape | Spans | Standalone starts with 929 | Standalone → stripped length |
|---|---:|---|---|
| non-negative integer | 2,320 | yes | 2→1 (190), 3→2 (777), 4→3 (575), 5→4 (562), 6→5 (323), 7→6 (172), 8→7 (28) |
| negative integer | 307 | yes | (included in the length counts above) |
| `ERR` | 74 | no | 3→3 (74) |

Total spans 2,701 = 2,627 with a 929 + 74 `ERR` `[host-int]`. Multi-span rows with a difference: 19.

## 3. Which side differs from the R1 fix on main

- R1 (commit `9d55f3d`, merged in `2a41be5`) changed only the **runtime**: `encode_calc_result_tokens` drops a
  leading 929. It did not change `encode_conversation_with_bot_and_calc_mask` in `train/stage3_dataset.py`.
- So, on `main`, **training is the side that differs from the R1 fix**: it keeps 929 before every non-ERR result.
- Caveat that changes the reading `[host]`: the v2 plan says the shipped injection *with* 929 gives 0/133 loops
  (`docs/STAGE3_RESEARCH_PLAN.md` R1′ section; E038a), and the stripped mode gives 7/133. The R1 log
  (`agent_state/LOG.md`, R1 entries) and `experiments/R1_runtime_injection/results.csv` report that after the R1
  change the injected-mode census is **7/133**. In other words, the R1 fix moved the runtime into the stripped
  mode that E038a measured as looping. The training corpus (with 929) still matches the v2 shipped injection.
- This is a conflict between the R1 fix and the v2 "keep the shipped injection with 929" decision. It is not
  resolved here. See `experiments/R1prime_run/hypothesis.md` for how the single arm handles it, and
  `agent_state/DECISIONS_AGENT.md` for the logged note.

## 4. Consequence for R1′

- The whole train/runtime mismatch is one token per non-ERR result span. There is no spacing or
  result-digit mismatch to fix.
- Making training match the current runtime is a one-line change in the training encoder (strip 929 from
  each result span). It is the arm in `hypothesis.md`. It must not be trained until the runtime/shipped
  question above is decided.

## 5. Limits

- Counts are tokenization only `[host-int]`. They say nothing about model behaviour; behaviour numbers
  (loop counts) are `[host]` and come from the R1 and E038 logs.
- The taxonomy script is a read-only analysis; it does not train, change weights or read the eval split.
