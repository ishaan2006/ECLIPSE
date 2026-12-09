# X11 hypothesis: do passing and failing selection rows use different FFN banks?

## Planned change
No weights change. The 133 selection rows are regenerated in shipped unconstrained greedy mode; the replies must
reproduce the O1 records (76 pass, 57 fail), else the run is reported as not reproduced. Passing-row sequences and
failing-row sequences are collected as two observatory runs. Noise floor: 5 random label shuffles (76/57 splits, fixed
seeds), each collected as two runs.

## Prediction
[host, mine] A small but visible difference: per-layer expert-share TV(pass, fail) exceeds the largest TV seen in the
5 shuffled splits for at least one layer. n is small (133 rows), so any positive result is a lead, not proof.

## Kill criterion
Falsified (no pass/fail difference in banks) if for every layer TV(pass, fail) <= the maximum shuffled-split TV for that
layer. Same rule applied to mean activation rate per layer.

## Baseline
Shuffled-label splits are the baseline. O1 records `experiments/O1_selection_baseline/records_shipped_runtime_injection.jsonl`.

## Split and decode mode
133 selection rows (`split_selection_rows_out_of_training`, 0.05, seed 20261112). Decode: shipped, unconstrained, greedy.
