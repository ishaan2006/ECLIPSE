# X07 hypothesis: which banks separate addition from multiplication? [host]

## Question
Which FFN banks separate addition from multiplication?

## Planned change
Compare the internal bank activations and routing shares for addition versus multiplication.
Inputs:
1. Exact user prompt pair: "13 plus 29" versus "13 times 29" (anecdote pair, n=1).
2. Distribution set: 20 operand pairs evaluated under addition ("A plus B") versus multiplication ("A times B").
Both evaluated under shipped unconstrained greedy decoding with `<calc>` runtime injection.

## Prediction
Operation type shifts expert routing in early-to-mid layers (layers 0–2), with maximum layer routing total variation (TV) exceeding 0.15 between addition and multiplication prompt sets.

## Falsifying number
Falsified if the maximum layer routing TV between addition and multiplication sets is <= 0.05 (operation identity produces negligible routing differentiation across banks).

## Baseline & Checkpoint
Shipped student checkpoint `build/S3-T19b/student_best.pt` (sha256 2d441a07...). Shipped unconstrained decode mode.
