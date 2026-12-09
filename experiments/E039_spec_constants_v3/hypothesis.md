# E039 (as specified): constrained <calc> decoding with the plan's constant set, shipped mode

Label: [host]. Source: docs/STAGE3_RESEARCH_PLAN.md (E039 rule and constant set) and claude/STAGE3_UNIFIED_PLAN.md
section 4 (E039) and section 7 (kill criterion). This run replaces run 1 in experiments/E039_constrained_calc_decoding_plan_v3,
which used an empty constant set and is recorded as a deviation there.

## Planned change
One change: inside a <calc> span, a number may be typed only while its digits remain a prefix of an allowed number. The
allowed numbers are the numbers the user typed (S = U) plus the 15-number constant set of the plan:
C = {1000, 60, 100, 12, 3, 7, 16, 24, 36, 5280, 3600, 168, 365, 10, 2}.
Operators, ')' and '</calc>' are allowed only when the current number is empty or in S. Everything else is unchanged:
same checkpoint, shipped runtime injection, greedy decoding, top-k 32, no weight change, no training.
Tags: the rule and the constant set are [v2] (plan E039). The fallback logging and 5 percent monitor are [v2] [paper: 05].
The choice to measure all of S plus C in shipped mode is [mine] and matches the plan's step 2.

## Prediction
[v2] Selection correct rows: 100 to 110 of 133 (baseline 76/133, same mode, O1). The O26 oracle ceiling is 117/133.
This prediction was set in the plan before run 1, and is not changed after seeing run 1.

## Kill criterion
[v2] Gate (O46): b - c >= 5 against the 76/133 baseline, one-sided exact sign test p < 0.1. b = candidate gains, c = losses.
If b - c < 5, the experiment is killed. Monitor (not a kill): fallback rate above 5 percent.

## Baseline
The same S3-T19b student in shipped runtime-injection mode, per-row records in
experiments/O1_selection_baseline/records_shipped_runtime_injection.jsonl (76/133, reproduced on MPS).

## Split and decode mode
Split: the 133 selection rows only (split_selection_rows_out_of_training, fraction 0.05, seed 20261112).
No probe rows (F51 is not read). No 150-row eval rows. No training.
Decode mode: shipped (runtime injection). Device: mps. Counts are exact only within one device.
Reported: correct rows, b and c, fallback rate, class A rows fixed, rows moved into B or D, per-category accuracy.

## Controls
No size knob, so no budget ladder. No weight edit, so no size-matched random control. The no-op setting is the baseline.
