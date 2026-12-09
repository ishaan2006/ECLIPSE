# E039: constrained <calc> decoding, shipped mode, selection rows only

Label: [host]. Source: claude/STAGE3_UNIFIED_PLAN.md, section 4 (E039) and section 5b (O25 before E039).
Name note: this folder is E039_constrained_calc_decoding_plan_v3. An older folder with the same E-number exists on another
branch for a different experiment (loop direction). This hypothesis is identified by its committed stamp, not by the number.

## Planned change
One change: inside a <calc> span, a number may be typed only if its digits stay a prefix of an allowed number, and the
allowed numbers are the numbers the user typed in the prompt. Everything else is unchanged: same checkpoint, same shipped
runtime injection, same greedy decoding, same top-k of 32, no weight change, no training.
Tags: the constraint rule is [v2] (plan section 4, E039). The fallback logging and the fallback-rate monitor are [v2]
(plan, E039 runtime invariant [paper: 05]). The empty constant list (no known constants) is [mine]: the plan allows known
constants, and none are added in this run.

## Prediction
[v2] Selection correct rows: 100 to 110 of 133 (baseline 76/133 in the same shipped mode, O1).
Ceiling: 117/133, the oracle-copy diagnostic from O26 on the same rows. A result above 117 would be a bug, not a finding.
[mine] The fallback rate to unconstrained decoding stays at or below 5%.

## Kill criterion
[v2] Gate (O46): b - c >= 5 against the 76/133 baseline, with one-sided exact sign test p < 0.1.
If b - c < 5, the experiment is killed. Monitor (not a kill): fallback rate above 5% trips the reward-hacking monitor.

## Baseline
The same S3-T19b student in shipped runtime-injection mode, with its saved per-row records
(experiments/O1_selection_baseline/records_shipped_runtime_injection.jsonl, 76/133, reproduced on MPS).

## Split and decode mode
Split: the 133 selection rows only (split_selection_rows_out_of_training, fraction 0.05, seed 20261112).
No probe rows (F51 is not read here). No 150-row eval rows. No training.
Decode mode: shipped (runtime injection). Device: mps. Counts are exact only within one device.
Measures reported: correct rows, b and c against the baseline, the fallback rate (fallback decisions divided by decisions taken
inside spans), class A rows fixed, rows moved into classes B or D, and per-category accuracy.

## Controls and ladders
No size knob, so no budget ladder. No weight edit, so no size-matched random control. The no-op setting is the baseline itself.

## Jaccard check
Compared with the previous hypothesis in this line (O1 baseline): the wording overlaps only on the shared template words.
Overlap is well below 0.7, so no forced strategy change is triggered.
