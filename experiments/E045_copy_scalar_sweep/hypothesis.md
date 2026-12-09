# E045: copy-scalar sweep with a no-op guard

## Hypothesis and provenance

[paper: 09] The copy operator is a bounded interface, so test a small scalar sweep and retain an edit only when it beats the current no-op setting. The operator is `logits += gate * scalar * context_presence`; the current scalar is 1.5.

## Prediction

[mine] Little or no gain, because E038e found that the gate is about 0.95 to 0.99 everywhere and does not discriminate.

## Sweep and decision rule

[paper: 09] Sweep `{0.5, 1.0, 1.5, 2.0, 3.0}` at inference with no training. **1.5 is the required no-op** (the current value) and must be included. Keep a variant only if it beats 1.5 by the standard paired gate: `b - c >= 5` on the 133 selection rows and one-sided sign-test `p < 0.1`, with the required no-regression checks.

[paper: 08] Apply the budget-ladder rule: report whether the best scalar changes with digit length, since an edit can show no change at one setting and then jump at another.

## Kill criterion

[mine] **No-op wins: close E045.** If no changed scalar beats the 1.5 no-op by the standard gate, keep the no-op and end the experiment without an edit.


## Planned change

[mine] Set the inference-time copy operator multiplier to each preregistered scalar while keeping the checkpoint, shipped constrained `<calc>` decoding, row order, and all other settings fixed. No training occurs.

## Baseline

[v2] The incumbent checkpoint is `build/S3-T19b/student_best.pt`; E039's constrained shipped mode scored 111/133 on selection [host]. The exact 1.5 multiplier is the no-op baseline for this sweep.

## Split and decode mode

Selection is limited to the fixed 133 arithmetic rows derived by `split_selection_rows_out_of_training`, in E039 constrained shipped mode with runtime `<calc>` result injection. No probe or 150-row eval data are read.

## Kill criterion

[mine] Reject every non-no-op scalar unless its paired comparison against 1.5 has `b - c >= 5` and one-sided exact sign-test `p < 0.1`. The no-op wins if none qualify. Report per digit length from selected-row prompt number lengths; a length-specific winner does not override the paired keep gate.
