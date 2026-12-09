# E048 hypothesis: shipped decode mode for the Stage 3 integer runtime

Written 2026-11-12 before any E048 run. Labels: `[host]` QAT float model, `[host-int]` integer reference.
Nothing here is an emulator or device claim.

## Question

The deployed integer runtime (`reference/stage3_chat_runtime.py`) still writes wrong `<calc>` expressions
(golden fixture: "what is 6 * 7?" gives `66*777`). Three runtime-only choices are open. None changes weights.

1. **Constraint** inside `<calc>`, on token IDs, so it ports to C without text handling:
   - `none`: current behaviour.
   - `numbers`: a digit is allowed only while the number being written stays a prefix of an allowed number; a
     number may end only when it is an allowed number. Allowed numbers are the digit runs in the context tokens
     plus 15 constants (every number that appears in a training `<calc>` but not in its context at least 5
     times, counted on the 2,524 training rows that exclude the selection split):
     1000, 60, 100, 12, 3, 7, 24, 36, 16, 365, 3600, 5280, 10, 168, 2.
   - `grammar`: `numbers` plus expression grammar (operand/operator alternation, balanced brackets, `</calc>`
     only after a complete operand at depth 0, no non-expression tokens). Every finished span is valid syntax.
   - `grammar_once`: `grammar` plus a use count. A context number may be used as often as it occurs in the
     context, a constant once per span.
2. **Prompt encoding**: `whole` (the prompt string encoded in one call, as the goldens and the selection
   baseline do today) or `segments` (each segment encoded separately, as
   `encode_conversation_with_bot_and_calc_mask` does for training, which puts token 929 before `<user>`, `<bot>`
   and the style token).
3. **Result injection**: `strip929` (R1, current) or `keep929` (the standalone encoding, which is what the
   training encoder produces after `</calc>`).

## Data and metric

The 133-row selection split only (`split_selection_rows_out_of_training`, seed 20261112). The 150-row
arithmetic eval, the probe split and the 45-conversation eval are not read. Checkpoint `build/S3-T19b/student_best.pt`.
A row is correct when the first `<calc>` expression the model writes evaluates to the gold result.
Paired rule from `docs/E038_edit_plan.md`: b = wrong to right, c = right to wrong; keep a change only if
b - c >= 5 and a one-sided exact sign test gives p < 0.1.

## Predictions

- P1. Baseline (`none`, `whole`, `strip929`) `[host-int]` is 70 to 82 of 133 (QAT measured 76). [falsified outside]
- P2. `grammar` beats `none` under the paired rule and lands at 100 to 118 of 133. [falsified if the rule fails]
- P3. `grammar` is at least as good as `numbers` (c <= b), with 0 syntax-invalid spans. [falsified if c > b or any
  finished span is invalid]
- P4. `grammar_once` does not pass the paired rule against `grammar` (gain under 5 rows). [falsified if it passes]
- P5. `segments` beats `whole` under the paired rule in `none` mode. I hold this at about even odds: the model
  has only ever seen 929 before `<bot>`. [falsified if b - c < 5 or p >= 0.1]
- P6. `keep929` gives at most 1 reply with a repeated `</calc>`; `strip929` gives at least 5. [falsified otherwise]
- P7. Constraint coverage: `grammar` accepts at least 99% of gold training expressions (2,524 training rows),
  `grammar_once` at least 99%. [falsified below 99%; a constraint that rejects gold answers is not kept]

## Decision rule (fixed now)

- Constraint: the simplest variant that passes the paired rule against `none` and that no stricter variant
  beats under the same rule.
- Prompt encoding: `segments` only if P5 passes; otherwise it stays an open, documented mismatch.
- Injection: the mode with fewer repeated-`</calc>` replies; on a tie, `keep929` because it equals the training
  sequence by construction.
- The decisions are made on `[host-int]` INT8 numbers. The chosen mode is then run once on the grouped-INT4
  packed weights (S3-T21, group 32) and must stay within 3 rows of the INT8 result, or the result is reported
  as a storage regression.
- Exploratory `[host]` QAT runs of the same grid are reported but decide nothing.
