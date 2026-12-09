# S3-TC01: Optimizing `stage3_tool_constraint` Token Selection & Constant Gating

Written: 2026-11-17 (before running iterations).

## Problem (`docs/STAGE3_SCOPE_TOOL_USE.md` section 10.9 & `ECLIPSE_AI_IMPROVEMENTS.md` I200)

`reference/stage3_tool_constraint.py` adds constants `0..10` and `0.5` to `UNIT_CONSTANT_NUMBERS` so algebra expressions (`2*x`, `x^2`) are reachable. Because `3` is now a valid complete constant, a prompt number like `32` in `"8 times 32"` can be cut short to `8*3` if the model puts slightly higher logit on `</calc>` or an operator after `3` than on `2`. Conversely, blocking constants `0..10` breaks genuine algebra (`2*x`, `x^2`) and unit conversions (`96/12`).

## Seed & Evaluation Suite

- **Seed (`initial_program.py`):** Plain argmax over `constraint.allowed_token_ids()` with all `TOOL_CONSTANT_NUMBERS` always enabled (matching current `stage3_chat_runtime.py` behavior).
- **Benchmark (`evaluator.py`):** 100 test cases across 4 categories (multi-digit arithmetic with constant-prefix traps, algebra word problems needing `0..10`, unit conversions needing `12/60/24/365/5280`, and decimal/multi-equation spans), evaluated under 3 calibrated logit-noise regimes:
  1. Clean teacher-like logits (`bias=0.0`)
  2. Mild premature-close/constant-attraction bias (`+1.2` on `</calc>`/operators when a partial number is already a valid constant)
  3. Strong premature-close/constant-attraction bias (`+2.2`)

## Falsifiable Predictions

1. **Seed baseline:** Seed argmax will score `< 0.70` `combined_score` under premature-close bias because `32`, `105`, `128`, `75`, `245` get truncated to `3`, `10`, `12`, `7`, `2`.
2. **Improved token selection:** Within 5 iterations, evolving prefix-extension preference + context-gated unit constants will achieve `combined_score >= 0.90` with `100%` legal tokens and `>= 0.90` genuine-constant recall (i.e., without breaking `2*x`, `x^2`, or `/12`).
