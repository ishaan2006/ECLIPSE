# S3-TOK-OE: OpenEvolve optimization of `infer_stage3_tokenizer` (`S3TOK`, `[CEmu-ti84ce-os5.8.2]`)

Written: 2026-11-17 (before running OpenEvolve).

## Seed & Baseline

- **Seed program:** `experiments/S3_tokenizer_openevolve/initial_program.c` (from `calc/infer_stage3_tokenizer/src/main.c`).
- **Target:** Headless CEmu on OS 5.8.2 Python ROM (`[CEmu-ti84ce-os5.8.2]`), encoding & decoding all 20 golden prompts (`S3TKG` + `S3TKN`).
- **Measured seed baseline (`[CEmu-ti84ce-os5.8.2]`):**
  - `tok_ticks`: **`4,053,656` 32,768 Hz ticks** (~**123.7 seconds** for 20 prompts, ~6.2 s/prompt)
  - `mismatch_count`: `0`, `decode_mism`: `0`, `tokens_total`: `384`, `token_fnv1a32`: `2436909761`, `decode_fnv1a32`: `2287476072`.

## Mechanism for Improvement

1. **O(1) Hash Table for `find_token_id_for_piece_bytes`:** Currently, every BPE candidate pair performs a linear scan over all 1,021 vocabulary records in serial flash (`S3TKN`). Prebuilding a 2,048-entry open-addressing hash table in RAM inside `setup_tokenizer()` (~4–8 KB RAM) turns ~1,021 flash comparisons into ~1–2 probes.
2. **Incremental Pair-Score Caching / Symbol ID Tracking:** Caching `symbol_token_id[]` and only recomputing adjacent pairs `(left-1, left)` and `(left, left+1)` after a merge avoids O(N^2) re-lookups.

## Falsifiable Predictions

1. **Existence of faster bit-exact tokenizer:** OpenEvolve (`gpt-6.2-sol`) will find a candidate with `0` mismatches (`token_fnv1a32 == 2436909761`, `decode_fnv1a32 == 2287476072`) and `tok_ticks < 4,053,656`.
2. **Magnitude:** Best bit-exact candidate will achieve **`combined_score >= 50.0`** (`tok_ticks <= 81,073`, i.e., **>= 50× speedup**, < 2.5 seconds for all 20 prompts). **Falsified** if best score `< 50.0`.
