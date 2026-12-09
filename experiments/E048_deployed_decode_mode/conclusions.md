# E048 conclusions

All counts are rows of the 133-row selection split. `[host-int]` is the integer reference with INT8 weights
unless "packed" is stated; `[host]` is the float QAT model. One checkpoint, greedy decoding, one run per cell
(the decoder is deterministic). Nothing here is an emulator or device result, and the 150-row arithmetic eval
was not read.

## Decision (by the rule fixed in hypothesis.md)

Shipped decode mode: **`numbers` constraint, `whole` prompt encoding, `keep929` injection.** It is now the
default of `generate_chat_reply` (`SHIPPED_CALC_CONSTRAINT_MODE`, `SHIPPED_KEEP_RESULT_LEADING_SPACE`).

| Mode | Correct | Valid syntax | Replies with repeated `</calc>` |
|---|---:|---:|---:|
| Before: `none`, `whole`, `strip929` `[host-int]` | 77 | 130 | 9 |
| Shipped: `numbers`, `whole`, `keep929` `[host-int]` | 107 | 130 | 0 |
| Shipped mode on packed INT4 group-32 weights `[host-int]` | 108 | 131 | 0 |
| Shipped mode on the float model `[host]` | 110 | 130 | 0 |

Paired against the old mode `[host-int]`: 30 rows wrong to right, 0 right to wrong, one-sided p = 9.3e-10.

## Predictions

- P1 held. Baseline 77 (predicted 70 to 82).
- P2 held. `grammar` 108, paired 31/0 against `none`.
- P3 held. `grammar` against `numbers`: b = 1, c = 0. Every span `grammar` closed was valid; its 2 non-valid
  rows wrote no `<calc>` span at all. `numbers` closed one unbalanced span, `(48-69`.
- P4 held. `grammar_once` gains 2 rows over `grammar` (p = 0.25), under the 5-row rule.
- P5 **falsified.** Training-matched `segments` prompts against `whole`: b - c = 1 with no constraint (10/9)
  and 3 with `grammar` (6/3, p = 0.25) `[host-int]`; -1 and -1 on the float model `[host]`. The model does
  not depend on token 929 before `<user>` and `<bot>`.
- P6 held. `keep929`: 0 replies with a repeated `</calc>` in every configuration. `strip929`: 6 to 9.
  Injection never changed which expression was written (b = c = 0), as expected: it acts after the span.
- P7 held. Of 2,556 gold spans in the 2,524 training rows, `numbers` and `grammar` accept 2,550 (99.77%) and
  `grammar_once` 2,546 (99.61%). Rejected gold spans are the few with a number that is neither in the context
  nor a constant (`25*100`, `365+1`, `6*5*4*3*2*1`).

## What the rule decided and what it did not

- Constraint: `numbers` passes against `none`, and neither stricter variant beats it by 5 rows, so the simplest
  one ships. `grammar` (+1 row, never worse on a row, no unbalanced spans) and `grammar_once` (+3 rows) stay in
  `reference/stage3_calc_constraint.py` as measured options. With 133 rows this experiment cannot separate
  them from `numbers`.
- Prompt encoding: not changed. Both encodings score the same within noise, so the mismatch with training is
  real but harmless at this sample size. A third encoding (user text tokenized on its own, special tokens added
  by ID) was not measured; a runtime that builds prompts that way needs its own run.
- Injection: `keep929`. This reverses R1. R1 assumed the training data has the result digits directly after
  `</calc>`; the training encoder tokenizes each segment separately and therefore writes token 929 first.

## What is still wrong (shipped mode, `[host-int]`, 26 wrong rows)

- About 15 rows choose the wrong operator or direction with correct numbers: `804*12` for `804/12`,
  `773*32` for `773/32`, `(25+15)*7` for `(25*7)-15`. Reverse conversion is 16/22 and precedence 4/8.
- About 8 rows use a legal but wrong number: the same operand twice (`772+772`, `501-501`, `116/116`), or a
  context number cut down to a unit constant (`8*3` for `8*32`, `-816/7` for `-816/77`, `196*24` for `196*225`).
- 2 rows write no `<calc>` span, 1 row is an overflow case answered with a small expression.

These are training problems, not decoding problems: the constraint cannot know which operator or which allowed
number is meant. The oracle ceiling for fixing operand copying alone was 117/133 on the float model
(`stage3-orchestrate-agent-swarm`, O26), so the constraint already recovers most of what decoding can.

## Other observations

- Storage quantization moves individual answers even when the total holds: packed INT4 against INT8 in the
  shipped mode is 108 against 107, but 21 rows differ (11 gained, 10 lost). The same holds for the float model
  against INT8 (110 against 107). A conversion check on loss alone does not show this.
- No constrained step ever had an empty candidate set (0 dead ends in 30 runs).
- The constraint needs at most 18 candidate tokens per step, all single-character `tok_v1` pieces.

## Limits

- One checkpoint, one split of 133 rows that comes from the training distribution (operands up to 3 or 4
  digits). The length-balanced probe split scored far lower on another branch (42/200 with a similar
  constraint); the shipped mode was not run on it here.
- The selection split has now been used to choose a decode mode. The 150-row arithmetic eval should be read
  once, in the shipped mode, before any accuracy figure is quoted.
- The decoded reply shows a space before the injected result (`</calc> 42 .`) because of token 929. That is a
  display matter for the chat UI.
