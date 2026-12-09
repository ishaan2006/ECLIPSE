# E044: Dust integer-exact polish

## Gate

[v2] Measure the gap between QAT forward (`[host]`) and the integer reference (`[host-int]`) on the 133 selection rows. **Skip E044 if the gap is less than 3 rows.** Run only when the gap is at least 3 rows.

## Hypothesis and method

[v2] If the gate opens, Dust-style zeroth-order updates through the exact shipped integer forward can reduce the mismatch by optimizing the model that is deployed. Use top-32 masking, top-1 routing, E039 constraints, and calculator injection. Add per-token Gaussian noise to linear-layer outputs, reward noise by its token loss change, give keys and values credit from later tokens with gamma near 1, update float shadow weights from reward-weighted noise times layer input, and requantize at the frozen shift. Start with one update to estimate MPS cost before the planned population and update sweep.

## Prediction

[v2] The plan's operative prediction is conditional: E044 is skipped when the QAT to integer gap is below 3 rows. If the gate opens, the method is an exploratory attempt to improve integer-exact performance; the plan gives no numeric gain prediction.

## Kill criterion

[v2] **Skip if the gap is under 3 rows.** If run, reject the candidate if it fails the standard selection gate (`b - c >= 5`, one-sided sign-test `p < 0.1`) or the no-regression limits; these common gates apply to all experiments.
