# E038 error localization results

All measurements are `[host]` on the fixed 133-row selection split. There was no training, no weight edit, and the 150-row arithmetic eval was not read or used. Full measurements are in `results.csv`.

## Results

### a. Loop census

| Model | Decode mode | Repeated `</calc>` | Result |
|---|---|---:|---|
| Student | no injection | 0/133 (0.00%) | `[host]` |
| Student | current injection | 0/133 (0.00%) | `[host]` |
| Student | leading 929 removed | 7/133 (5.26%) | `[host]` |
| Teacher | no injection | 113/133 (84.96%) | `[host]` |
| Teacher | current injection | 0/133 (0.00%) | `[host]` |
| Teacher | leading 929 removed | 29/133 (21.80%) | `[host]` |

The student repeat gate passes only in the counterfactual `strip929` mode. This triggers the separate original loop-direction branch. The later R1 runtime change remains a separate task and cannot alter these E038 measurements.

### b. Regime census

`results.csv` records K/M/C unit counts and K/M output-contribution shares for every layer and position class: expression digits, operators, brackets, `</calc>`, result digits, and other tokens. It also records the top 20 expression-digit unit shortlist scores per layer. All figures are `[host]`.

### c. Digit error direction

There were 61 unique wrong expression-digit positions across 133 rows, below the plan's 100-position reliability threshold. Split-half cosine by layer was 0.435, 0.452, 0.375, 0.331, 0.286, and 0.407 `[host]`; none reached 0.7. The top two layers held 41.1% of summed direction norms `[host]`. Direction injection left the wrong logit above the gold logit at 91.8%–98.4% of wrong positions `[host]`. The measured shortlist is in `results.csv`.

The error direction is unreliable, unstable, and diffuse.

### d. Inference k sweep

Free-running expression accuracy on the 133 selection rows was 76/133 at `k=32`, 53/133 at `k=48`, 26/133 at `k=64`, and 4/133 at `k=128` `[host]`. No `k>32` gained five rows; the gate fails. Paired b/c counts and bot-token losses for every tested k are in `results.csv`.

### e. Copy check

Layer-3 top attention selected a matching earlier prompt digit at 19/61 wrong expression-digit positions (31.1%) and 465/647 right positions (71.9%) `[host]`, a 40.7 percentage-point gap. Mean copy gate was 0.985 on wrong positions and 0.948 on right positions `[host]`.

## Gates

| Gate | Criterion | Result |
|---|---|---|
| E038a loop branch | Student repeat rate at least 5% in any mode | **PASS**: 7/133 (5.26%) in counterfactual `strip929`; run the original loop-direction branch as E039 |
| E038c digit direction | Stable (cosine at least 0.7) and concentrated (top two at least 50%) | **FAIL**: max cosine 0.452; top two share 41.1%; only 61 wrong digit positions |
| E038d k sweep | Some `k>32` gains at least 5 selection rows | **FAIL**: best `k>32` was 53/133 versus 76/133 at `k=32` |
| E038e copy check | Diagnostic only; no edit gate | 40.7 point lower attention-hit rate on wrong positions; supports copy-mechanism investigation |

No value here uses the 150-row arithmetic eval. There are no CEmu or device results.
