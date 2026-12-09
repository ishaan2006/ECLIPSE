DRAFT

# R1': training context matches runtime injection

## Hypothesis and provenance

[v2] Keep the shipped injection with the leading 929 token. At the next retrain, encode injected results in training exactly as runtime injects them; result digits already have zero loss, so the change is limited to following context tokens. This replaces the old R1 and the loop-direction edit.

## Prediction

[mine] Aligning training context with the shipped runtime injection will preserve the current injected-mode baseline of 0/133 loops and avoid introducing loop regressions. Section 7 has no R1' prediction; this is a provisional, explicitly labeled prediction derived from the documented R1' baseline and goal.

## Evaluation and kill criterion

[mine] Evaluate on the 133 selection rows in shipped mode. Falsify and reject this context change if it causes any row to newly produce a loop relative to the current injected-mode baseline (0/133), or if the standard selection gate (`b - c >= 5`, one-sided sign-test `p < 0.1`) and no-regression checks are not met. Do not use the probe split for selection.
