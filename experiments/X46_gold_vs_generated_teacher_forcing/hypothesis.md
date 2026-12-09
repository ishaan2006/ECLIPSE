# X46 hypothesis: gold reply against generated reply under teacher forcing

Label: [host]. Checkpoint build/S3-T19b/student_best.pt, 133 selection rows (seed 20261112), device mps.
Measurement only; no training, no eval rows.

## Setup
For each selection row, feed prompt + gold reply prefix (through the gold `</calc>`) with teacher forcing. At each
gold expression token (tokens after `<calc>` through `</calc>`) record whether the model argmax equals the gold token.
Failing rows are the 57 rows with numerical_correct = false in experiments/O1_selection_baseline/records_raw_no_injection.jsonl.

## Prediction
Failures are local, not compounding: under teacher forcing most failing rows already show at least one wrong argmax
inside the gold expression span (the model errs even when given the gold history).
- P1: at least 70% of failing rows have >= 1 teacher-forced argmax error in the gold expression span.
- P2: teacher-forced expression-token accuracy on passing rows is >= 0.98.

## Falsifying numbers
- P1 is falsified if fewer than 70% of failing rows (fewer than 40 of 57) have a teacher-forced error in the span.
- P2 is falsified if passing-row teacher-forced expression accuracy is below 0.98.
Note: rows that failed in free generation only because of a different but wrong-prefix style (not gold wording) are
still counted as failing; the gold expression is the reference.
