# E045 copy-scalar sweep results

All measurements are `[host]`, inference only, on the fixed 133-row selection split in shipped constrained `<calc>` mode with runtime result injection. No training, probe split, or 150-row evaluation was used. Checkpoint: `S3-T19b/student_best.pt` (`2d441a07eb1ec15a75eab6be0bc5d3a8251dc94171492f3986eeb5d5116cc602`); the scalar 1.5 setting is the no-op.

## Scores and paired gates

| Scalar | Correct / 133 | b | c | b-c | Exact p | Gate |
|---:|---:|---:|---:|---:|---:|---|
| 0.5 | 98/133 | no prompt digits | 13 | -13 | 1 | fail |
| 1.0 | 106/133 | no prompt digits | 5 | -5 | 1 | fail |
| 1.5 | 111/133 | no prompt digits | 0 | no prompt digits | 1 | fail |
| 2.0 | 109/133 | no prompt digits | 2 | -2 | 1 | fail |
| 3.0 | 106/133 | 3 | 8 | -5 | 0.967285 | fail |

## F67 budget ladder

Each scalar was run twice on the same deterministic inference workload. The repeated row-level outcomes were identical, so the observed repeat variance is zero; this is a deterministic replay check, not an estimate of sampling noise. F67 settings and adjacent-jump flags are in `results.json`.

## Digit length

Digit-length bucket uses the maximum digit count found among numbers in the final user prompt; `3+` combines three or more digits; `no prompt digits` is a separate one-row bucket.

| Max digit length | Best scalar(s) | Scores (correct / rows) |
|---|---|---|
| no prompt digits | 0.5, 1.0, 1.5, 2.0, 3.0 | 0.5: 0/1; 1.0: 0/1; 1.5: 0/1; 2.0: 0/1; 3.0: 0/1 |
| 1 | 1.0, 1.5, 2.0 | 0.5: 4/7; 1.0: 5/7; 1.5: 5/7; 2.0: 5/7; 3.0: 4/7 |
| 2 | 1.5 | 0.5: 39/51; 1.0: 41/51; 1.5: 44/51; 2.0: 43/51; 3.0: 43/51 |
| 3+ | 1.5 | 0.5: 55/74; 1.0: 60/74; 1.5: 62/74; 2.0: 61/74; 3.0: 59/74 |

## Verdict

No non-no-op scalar passed the paired keep rule (`b-c >= 5` and one-sided exact sign-test `p < 0.1`). Keep the 1.5 no-op. The per-length best scalars are descriptive only; they do not change the keep decision.
