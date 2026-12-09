# E045 three-seed replication addendum [host]

Plan fixed before additional runs. Seeds: **0, 1, 2**, with no replacements.
Seed 0 is the completed original experiment (465633c); retain its measurements,
then run seeds 1 and 2 for BOTH pointer and uniform control. Each arm resets the
PyTorch initialization seed and NumPy batch-sampling seed to the designated seed.
All other settings remain unchanged: frozen student, 20 epochs / 1,580 steps,
Adam lr 0.003, batch 32, 2,524 training rows. No tuning or early selection.

Evaluate ONLY the same fixed 133-row selection split (split seed 20261112), raw
greedy, without result injection. Never load the 150-row arithmetic eval or old
eval. Retain seed 0 artifacts; store separate seed artifacts and correctness
vectors for new runs. No model checkpoints are needed.

Prediction: pointer mean b-c >=5 and minimum b-c >0 against frozen baseline,
and mean pointer-minus-control correct-row gain >=3. Falsified if any fails.
Also report each original syntax/loss/significance gate for every seed.
Report per-seed b, c and exact one-sided binomial sign p = P[Binom(b+c,.5)>=b],
including when b<=c (unlike the original helper's conservative shortcut).
Report mean/min b-c and per-seed p for each arm; do not pool correlated rows
across seeds as independent observations. Report a separate seed-level sign
test on the three b-c signs, excluding ties, clearly limited by n=3.
