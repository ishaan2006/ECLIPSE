DRAFT

# R1′: train with runtime-matched context (one arm)

## Hypothesis and provenance

[v2] Training context should match the runtime injection, so that the model is trained on the context it is
run with. The arm is the single runtime-matched context change: in `encode_conversation_with_bot_and_calc_mask`,
each `<calc>` result span is encoded with `encode_calc_result_tokens` (leading token 929 removed), exactly as
`generate_bot_reply_with_calc_runtime` injects it on `main`.

[mine] The only difference between training and runtime is token 929 before each non-ERR result span
(2,627 records; 0 other differences) `[host-int]`, see `experiments/R1prime_run/analysis.md`. So this arm changes
no label, no loss mask and no token other than those 2,627 positions.

Open conflict, not resolved by this draft [host]: the R1 fix on `main` moved the runtime to the stripped mode,
where the injected-mode census is 7/133 repeats (`experiments/R1_runtime_injection/results.csv`). The v2 plan's
0/133 baseline is for the shipped injection with 929. Before any training, a human must choose which runtime is
shipped. This arm assumes the runtime on `main` is the target.

## Prediction

[mine] With training matched to the stripped runtime, the retrained student's loop count in matched mode falls
from the post-R1 injected-mode baseline of 7/133 toward the v2 baseline of 0/133. Falsified if matched-mode
loops stay at 7/133 or above, or if the selection gate below fails.

## Evaluation and kill criterion

[v2] Evaluate on the 133 selection rows only, in the runtime the model will ship with (matched mode). Reject the
arm if any of:
- matched-mode loops are above the v2 no-regression baseline of 0/133 (`[v2]`, from the R1′ section of
  `docs/STAGE3_RESEARCH_PLAN.md`), or
- the paired gate fails: b − c < 5, or one-sided sign-test p ≥ 0.1 (`[v2]`, `docs/STAGE3_UNIFIED_PLAN.md`
  section 6, "paired b - c >= 5 with p < 0.1").

Do not use the probe split or the 150-row eval for selection. No training is run under this draft.
