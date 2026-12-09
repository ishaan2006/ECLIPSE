DRAFT

# E040c on-policy GKD with edit-distance reward — [paper]

## Prediction

Mix the student's shipped-mode rollouts, scored by teacher reverse-KL, with off-policy rows; rank rollouts by normalized edit-distance reward and start random-expert sampling at `p = 0.1` `[mine]`. Prediction: this is the largest E040 gain, improving selection by 5 to 12 rows, partly overlapping E039.

## Kill criterion

Kill if paired selection gain `b - c < 5`, or if the probe split drops, as specified in section 7 of `docs/STAGE3_UNIFIED_PLAN.md`.

## Verification and limits

Selection uses the fixed 133 rows. Probe results are monitor-only and cannot select a checkpoint. No run has been performed; this file is a draft.
