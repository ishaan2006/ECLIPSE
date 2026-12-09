# E045 hypothesis [host]

Written and committed before any code or run. Follows the recommended next step in
`experiments/E038_error_localization/summary.md` (E038e: layer-3 attention matched a prompt digit at 31.1% of
wrong digit positions vs 71.9% of right positions, a 40.7-point gap).

## Claim

The frozen student's remaining arithmetic errors are copy errors: inside `<calc>` the existing copy operator
boosts ANY token that appeared earlier in context (set membership), not the next digit in sequence. A small
learned pointer head, which selects a source position in the prompt and copies the digit token that
followed the matching context, will fix digit copying and raise selection answer accuracy.

## Design (smallest version)

- Frozen `build/S3-T19b/student_best.pt` (no base weight changes). Only a new pointer head trains
  (query/key projections 256->64, a scalar gate, ~33k parameters).
- Active only at positions whose input is inside `<calc>` ... `</calc>`; elsewhere logits are bit-identical
  to the base model. Candidate sources: digit-bearing tokens in the context before the most recent `<calc>`.
- Source key = final hidden state at position j-1 (the situation preceding token j), so the pointer is
  sequence-aware. Output boost = gate * scale * softmax-over-sources mass scattered onto source tokens.
- Trained with cross-entropy on bot tokens inside `<calc>` using TRAINING rows only (selection split
  excluded). Fixed schedule written here, no tuning on selection rows: 20 epochs, Adam lr 3e-3, batch 32
  rows, seed 0.
- Control arm (same head and schedule, but pointer scores forced uniform, i.e. a learned set-membership
  boost over prompt digits). Isolates "pointer" from "more training of a gate".
- Evaluation ONLY on the fixed 133-row selection split (`split_selection_rows_out_of_training`, seed
  20261112), raw greedy generation without result injection, same metric as E036/E039 (baseline 76/133
  answer-correct, 129/133 syntax-valid, bot loss about 0.3037). The 150-row arithmetic eval and old eval are
  not opened.

## Falsification

The hypothesis is falsified if ANY of the following holds for the pointer arm vs the unedited student:

1. Paired `b - c < 5` on selection answer-correct rows (b = wrong-to-right, c = right-to-wrong), or
   one-sided exact sign test `p >= 0.1`.
2. Selection syntax-valid rows fall below 127/133, or selection bot-token loss rises by more than 0.01 nats.
3. Pointer arm gains fewer than 3 more correct rows than the control arm (the effect is then not
   attributable to pointer selection).

Secondary (reported, not gating): teacher-forced wrong expression-digit positions (E038 baseline: 61).
