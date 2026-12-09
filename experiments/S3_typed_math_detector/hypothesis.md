# S3-TM01: Optimizing `detect_typed_math` (Typed-Math Front-End & Zero-False-Positive Router)

Written: 2026-11-17 (before running iterations).

## Problem (`docs/STAGE3_SCOPE_TOOL_USE.md` section 10.2, 10.8, 12.2 & `ECLIPSE_AI_IMPROVEMENTS.md` I194/I195)

`reference/stage3_tools.py::detect_typed_math` deterministically intercepts typed math prompts so the 4.4M model does not have to be called. However:
1. It misses common typed-math forms: `"15% of 80"`, `"solve x+y=30, x-y=4"` / `"and"`, `"can you solve 2x+5=17"`, `"solve for z: 3z-9=0"`, `"find x and y: ..."`, `"square root of 16"`, `"351 plus 905"`.
2. It falsely accepts ISO dates like `"2026-11-17"` as `2026 - 11 - 17`!
3. It must preserve 100% compatibility with all existing `test_stage3_tools.py` assertions and never intercept word problems, out-of-scope requests (`"differentiate x^2"`), or chit-chat with numbers (`"hi, I'm in grade 9"`).

## Falsifiable Predictions

1. **Seed baseline:** `initial_program.py` will pass all 20 existing tests, but score `< 0.70` `combined_score` on the extended typed-math + false-positive suite.
2. **5 iterations (`agy`):** Will achieve `combined_score >= 0.95` with `100%` pass on all 20 existing tests and `0` false positives on dates, word problems, out-of-scope, and chit-chat.
