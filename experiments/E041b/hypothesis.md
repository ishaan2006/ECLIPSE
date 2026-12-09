DRAFT

# E041b pointer-supervision auxiliary loss — [mine]

## Prediction

Adding layer-3 attention cross-entropy at expression-digit positions, weight `0.1`, against deterministic prompt-digit source positions will help if the E038e attention-miss mechanism is causal. Compare against the same loss with shuffled source positions.

## Kill criterion

Kill if the shuffled-label control matches the pointer-supervision result, as specified in section 7 of `docs/STAGE3_UNIFIED_PLAN.md`.

## Verification and limits

Use the fixed 133-row selection gate and the specified control. No run has been performed; this file is a draft.
