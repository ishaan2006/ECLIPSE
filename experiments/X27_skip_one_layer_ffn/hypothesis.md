# X27 hypothesis [host]
Question: which layers does the task depend on? Skip the entire FFN (residual only) of one layer at a time, layers 0..5 (zero-indexed), at all positions.
Prediction: every single-layer skip drops the score by at least 10 rows (at most 66/133), i.e. the task depends on all six layers.
Falsified if any layer skip scores 74/133 or more (loses 2 rows or fewer, layer unneeded).
