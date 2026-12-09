# R27 decode-mode axis [host-int]

Implementation: `tools/ffn_observatory/research/decode_modes.py` (library plus `python -m tools.ffn_observatory.research.decode_modes --records <jsonl> [--expected-row-ids <txt>] [--pool-across-modes]`).
Acceptance: `tests/test_ffn_research_decode_modes.py` (synthetic fixtures only; no protected data, no checkpoint).

## Modes

| Mode | After `</calc>` | Reference |
|---|---|---|
| `no_injection` | nothing inserted; the model continues | none (hand-computed fixtures) |
| `shipped_injection` | standalone result encoding, leading token 929 kept | `reference/stage3_chat_runtime.py` with `SHIPPED_KEEP_RESULT_LEADING_SPACE = True` |
| `strip929` | same encoding with a leading 929 removed (`encode_calc_result_tokens`) | counterfactual; R1 runtime behaviour before the shipped setting changed |

Naming note: E048 calls `strip929` "current R1". The shipped configuration later switched to keeping 929 (`reference/stage3_chat_runtime.py`). This module uses `shipped_injection` for the shipped configuration, so the two names refer to different modes.

## Origin ledger

Every generated token has one origin:
- `model_generated`: model choice (argmax or constrained choice) whose ID is not in the prompt.
- `prompt_copied`: model choice whose ID occurs in the prompt. This is a lexical proxy, not evidence of a copy mechanism.
- `runtime_injected`: inserted after `</calc>`. Never a model prediction and never counted as copying, even when the ID occurs in the prompt.

Prompt tokens are not generated and are counted only through `prompt_token_count`. `validate_record` checks that every injected span has origin `runtime_injected` and matches its token IDs.

## Contract and comparability

`DecodeContract` holds model SHA-256, tokenizer SHA-256, measurement label (`[host]`, `[host-int]`, `[CEmu-standin-rom]`, `[ESTIMATE]`; never `[device]`), constraint mode, reply cap and context cap. Its hash also covers the mode definitions and the SHA-256 of `reference/stage3_chat_runtime.py`. The mode is not part of the contract, so one contract can run all three modes.

## Metrics

- `summarize_by_mode` (default): one summary per mode with recorded, unknown (absent) and unscored counts, correct count, rate, and origin token counts.
- Missing records are `unknown_row_count`. A rate with no scored rows is `null`. A row with no calc is an incorrect row, not unscored.
- `summarize_pooled_across_modes` raises unless `pooling_explicitly_requested=True`, and its output is labelled as pooled.
- Mixed contracts within one summary, or two conflicting records for one row and mode, raise `mode mismatch`.
- A record for a row outside `expected_row_ids` raises.

## Correctness definition

Carried from E048: a row is correct when the first `<calc>` expression the model writes evaluates (`reference/stage3_calc_evaluator.py`) to the gold result. Missing gold gives `expression_correct = null` (unscored).

## Not done here

- No real checkpoint run and no MPS run; the real demo on training-corpus rows is optional and not part of this change.
- The record schema is per-row JSON; no database table was added.
