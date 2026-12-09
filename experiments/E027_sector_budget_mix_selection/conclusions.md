# E027 conclusions (CEmu-standin-rom ticks, ESTIMATE per-token total, host-CPU quality)

Selection (greedy by ticks saved per extra byte, sector-feasible at each step):
- 18 of 42 matrices in INT8 (25 % of MACs per token), 42 sectors by the model.
- Mix ticks per token (sum of isolated layer calls, ESTIMATE): 1,602,700 vs 1,901,142 all-ternary LUT: ratio 0.843.
- Send-only fit test in CEmu: 63 of 63 AppVars accepted (name order). The model's count (42 sectors) equals the count from
  the real .8xv sizes, checked by the script.
- Host quality (host-CPU, same validation windows): baseline 1.530352, mix 1.530332, fixed INT8 for all 42 matrices
  1.530351 nats. The mix costs no measurable quality at this checkpoint.

Hypothesis outcome (hypothesis.md):
- Prediction 1 (8 to 12 INT8 matrices): FALSIFIED. The greedy took 18. Small matrices (256x64, 16 KB extra per matrix)
  have a better ticks-per-byte ratio and pack well, so more of them fit. The "35 to 45 % of matrices" part held (43 %).
- Prediction 2 (ratio 0.78 to 0.86): HELD (0.843).
- Prediction 3 (all files accepted): HELD (63 of 63).

Caveats:
- The greedy is not a proven optimum; a knapsack over sector packing was not tried.
- Ticks are isolated layer calls (E024), so the ratio is an ESTIMATE of the per-token total, not a measured whole-token run.
- The E024 selection had 60 % INT8 MACs (31 matrices) and is not loadable. This set has 25 % INT8 MACs: that is the
  price of the 42-sector limit.
- The E024 `mix_quality_check_on_host.py` now accepts a selection and an output path (argv). The variant label was
  renamed to `mix_int8_per_row_selected_set`; the old E024 output JSON keeps its previous key.
