# X13 hypothesis: how much does the copy boost carry?

## Planned change
Inference-only. Run `tools/ffn_observatory/research/e039_selection_run.py --copy-scalar S` for S in {0, 1.5, 3}
(`copy_operator_scalar`, logits += gate * scalar * context_presence). No training, no weight change.

## Prediction
[host, mine] The copy boost carries a large share of selection accuracy: scalar 0 scores at least 10 rows below scalar 1.5
(which must reproduce 111/133 as the no-op), and scalar 3 scores within 6 rows of 1.5. Existing E045 numbers (3.0 gives 106/133)
are not used to tune this prediction beyond what is stated here; the 0 value is new.

## Kill criterion
Falsified if correct(0) >= correct(1.5) - 9, i.e. removing the boost costs fewer than 10 rows. The 1.5 run must give 111/133 or
the whole experiment is reported as not reproduced.

## Baseline
Scalar 1.5 (the checkpoint's configured value) = 111/133 in E039 constrained shipped mode (experiments/E045_copy_scalar_sweep).

## Split and decode mode
133 selection rows, E039 constrained shipped mode with runtime `<calc>` result injection and the plan constant set. No probe or 150-row eval.
