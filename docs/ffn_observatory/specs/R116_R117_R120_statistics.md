# R116 / R117 / R120 paired statistics [host]

Implementation: `tools/ffn_observatory/research/statistics.py` (CLI: `python -m tools.ffn_observatory.research.statistics`).
Acceptance: `tests/test_ffn_research_statistics.py`. Reuses `gates.one_sided_exact_sign_test_p_value` (R46) and
`noise_floor.summarize_noise_floor` (R40) output without changing either module.

Everything here is host arithmetic on synthetic or explicitly supplied rows. Labels are `[host]`. Nothing is a
calculator, device or training-run measurement.

## R116: paired bucket bootstrap intervals

`paired_bucket_bootstrap_intervals(rows, resampling_unit="row"|"cluster", resamples, seed, confidence_percent,
minimum_units_per_bucket, nonfinite_policy="fail"|"flag")`

- Input: `PairedRow(row_id, bucket, cluster_id, incumbent, candidate)`. Values are booleans (correctness) or numbers.
- Scored row: both values present and finite. `None` means unscored and never counts as zero.
- Declared metrics for booleans: `candidate_accuracy`, `incumbent_accuracy`, `paired_mean_difference` (proportion),
  `paired_change_pp`. For numbers: `paired_mean_difference` only.
- Buckets come from `bucket`. `bucket=None` rows appear in `overall` only (`rows_unassigned_bucket`).
- Resampling units: `row`, or `cluster` (source/template family). Units with no scored rows are not drawn.
  Replicates use `numpy.random.default_rng(seed)`, and the same draws serve every bucket.
- Percentile interval over replicates. Replicates where a bucket is empty are counted in
  `undefined_replicate_count` and are not zeroed.
- Status per column: `defined`, `undefined-denominator` (no scored rows: estimates are `null`),
  `insufficient-coverage` (fewer resampling units than `minimum_units_per_bucket`: estimate shown, no interval),
  `nonfinite` (flag policy only: estimates withheld). Nonfinite values fail collection by default.

## R117: exact paired power

- `paired_power(expected_net_gain_percentage_points, discordance_rate, number_of_rows, alpha, sidedness,
  net_gain_rule, minimum_net_gain_rows, minimum_net_gain_rate)`
- Model: each row is wrong->right with probability (d+g)/2, right->wrong with (d-g)/2, otherwise agrees. Given m
  discordant rows, wins ~ Binomial(m, pi), pi = (d+g)/(2d).
- Decision rule (R46 convention, strict): `wins - losses >= threshold` and exact sign-test p < alpha. The sidedness is
  `one_sided` (`P[Bin(m,1/2) >= b]`) or `two_sided` (exact McNemar `min(1, 2 P[Bin(m,1/2) <= min(b,c)])`).
  alpha must be in (0, 0.5]. Comparisons are exact integer arithmetic, so boundary cases are not float-sensitive.
- `net_gain_rule="absolute_rows"` (default, current R46 gate): the threshold stays 5 rows at every N. The output reports
  `required_net_gain_rows` so this is visible. `fixed_rate` uses `minimum_net_gain_rate * N`.
- Zero discordance: power 0, with the reason stated. Zero effect: the rejection rate is at most alpha.
- Impossible scenarios (|gain| > discordance) raise. The sensitivity table records them as `impossible-scenario`.
- `rows_for_target_power` scans a grid of row counts and returns the first grid point reaching the target. It is not
  monotone-guaranteed and is not a unique sample-size promise. The output says so.
- `simulate_paired_power` gives a seeded Monte Carlo rejection rate under the same row model for cross-checking.
- `sensitivity_table` builds a planning grid over gains, discordance rates and alphas.

## R120: paired effect-size view

`paired_effect_size_view(rows, dataset_id, resampling_unit, resamples, seed, noise_reference=None)`

- Reports the denominator (scored paired rows), `b` (wrong->right), `c` (right->wrong), discordance rate, net gain in
  rows and in percentage points, the R116 row/cluster interval (labelled as row uncertainty), one-sided exact p
  (R46 function) and two-sided exact McNemar p.
- Noise reference: `{"dataset_id": ..., "noise_floor": <summarize_noise_floor output>}`. It is combined only when
  `dataset_id` matches and `number_of_rows` equals the scored row count. Otherwise the numbers are `null` with status
  `incomparable-noise-reference`. Missing reference: `no-noise-reference`, never zeros.
- Training-seed SDs (converted to percentage points) are reported as separate quantities from the row interval. The
  flag `gain_exceeds_each_noise_sd` is true only if the net gain exceeds both SDs. It is a comparison, not an error bar.

## Usage

```sh
PYTHONPATH=$PWD .venv/bin/python -m tools.ffn_observatory.research.statistics bootstrap --rows rows.json --unit cluster
PYTHONPATH=$PWD .venv/bin/python -m tools.ffn_observatory.research.statistics power --gain-pp 3 --discordance 0.3 --rows 2000
PYTHONPATH=$PWD .venv/bin/python -m tools.ffn_observatory.research.statistics sample-size --gain-pp 5 --discordance 0.3 --target-power 0.8
PYTHONPATH=$PWD .venv/bin/python -m tools.ffn_observatory.research.statistics effect-size --rows rows.json --dataset-id <id> --noise-reference noise.json
```

Rows file: `{"rows": [{"row_id": "...", "bucket": "...|null", "cluster_id": "...|null", "incumbent": true|false|null, "candidate": ...}]}`.
Exit status 2 with a JSON error on invalid input.

## Verification

- Power: brute-force enumeration over all outcome sequences for N <= 6 (both sidedness, several gains and alphas);
  normal approximation at N = 2000 (tolerance 0.03); seeded Monte Carlo at N = 50 (tolerance 0.02).
- Exact tests: boundaries (p equal to alpha, net gain equal to 5, zero net gain, no discordant rows); one-sided p
  equal to `gates.one_sided_exact_sign_test_p_value` over 25 x 25 counts.
- Bootstrap: determinism by seed; pairing kept (identical models give an exact zero-change interval); correlated
  family fixture where the row interval is narrower than the cluster interval; all-null and real-zero buckets; rare
  bucket; unassigned rows; numeric values; nonfinite policy; invalid inputs.
- Effect size: hand-computed 10-row fixture (b=3, c=1; one-sided p = 5/16, two-sided McNemar p = 10/16); missing, mismatched and
  comparable noise references; all-unscored; zero discordance.

## Limitations

- Percentile intervals; no bias correction. Coverage is not simulated for these intervals.
- Power assumes independent rows. Cluster dependence is not modelled in R117; use R116 cluster intervals on real data.
- Planning scenarios are declared inputs, not estimates. Their outputs carry no evidential weight for any claim.
- The existing `noise_floor.summarize_noise_floor` (R40) is unchanged and still covers only mean accuracy over seeds.
