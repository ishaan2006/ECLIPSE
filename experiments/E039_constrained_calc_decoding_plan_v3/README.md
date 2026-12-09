# E039 run 1: DEVIATION, not the specified E039

Run 1 used an EMPTY constant set. The hypothesis tagged this as [mine], but the research plan specifies a 15-number
constant set (E039). The run therefore tests a different rule and is NOT the E039 gate result.

Result (records.jsonl, summary.json, gate_result.json): 55/133 correct against the 76/133 baseline; b (candidate gains, wrong to right) = 23, c (candidate losses, right to wrong) = 44, net -21.
Fallbacks: 0 of 1073 span decisions. The constraint forbade constants the baseline model needs (10, 16, 60), so it
substituted prompt numbers (for example 970/970 for 970/10). Kill criterion b - c < 5 trips for this variant.

The specified run is in experiments/E039_spec_constants_v3/. Its hypothesis is committed and stamped before it runs.
