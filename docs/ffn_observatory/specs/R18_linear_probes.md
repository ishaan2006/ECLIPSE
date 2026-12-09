# R18 linear probes with control task [host]

Implementation: `tools/ffn_observatory/research/linear_probe.py` (probe, controls, optional development-row fraction) and
`tools/ffn_observatory/research/probe_features.py` (site declaration, label derivation, split-guarded rows, feature
extraction, dataset hashes, learning curves, report). Acceptance: `tests/test_ffn_research_probe_features.py` and the
existing probe tests in `tests/test_s3_observatory_wave2_diagnostics.py`.

## What a probe run records

Every probe report carries:

- `site`: `{stage, layer_index, position_rule}`. Stage is `residual_input_before_layer`. Position rule is
  `row_query_position` (the row's `query_position`) or `last_token`.
- `label_derivation`: `row_field` (an integer field of the row) or `digits_remaining_in_expression_run`
  (`run_digit_count - digit_index - 1`, from two integer fields).
- `split` (always `training`), `split_role_principal` (`data_diagnostics`), `protected_split_used` (always false).
- `seed`, and `dataset_hashes`: sha256 of the row content, features (little-endian float64 plus shape), labels (int64),
  family names, split roles, site, and label rule; plus `dataset_sha256` over all of them. Counts of rows, families and
  feature dimension are recorded alongside.
- `probe`: the held-out accuracy, the shuffled-label control accuracy, chance, the held-out majority-class rate, the
  selected regularization, the held-out and development family lists, and
  `control_not_above_chance_by_two_standard_errors` (one-sided gate).
- `learning_curve`: one point per development-row fraction, with held-out accuracy, control accuracy, gap, and the row counts.
  The held-out families and rows are the same at every point.

Every number is labelled `[host]`.

## Rules the code enforces

1. **Rows come only through `split_access`.** `load_probe_rows` reads with principal `data_diagnostics` and purpose
   `linear_probe_development`. Only the `training` split allows that principal. Reads of `probe`, `selection` and
   `final_eval` raise `SplitAccessDenied`, and the denial is written to the guard's hash-chained log. `build_probe_report`
   also refuses any split name other than `training`.
2. **Declared sites only.** The adapter declares `stages`, each with its `layers` and `position_rules`. A requested
   site outside those raises `UnsupportedProbeSiteError` with the reason: unknown layer, undeclared position rule,
   or a missing stage (“missing capability”). A declared stage that the adapter cannot extract is refused too; it is
   never silently answered with residuals.
3. **Site mismatch is an error.** `check_site_matches_manifest` compares a requested site with the site stored with
   previously extracted features.
4. **Missing label fields are errors, never zeros.** `derive_labels` raises when a required field is absent, and
   raises `TypeError` for non-integers. Derived labels must be non-negative. A derived label of 0 is a real zero.
5. **Malformed rows fail fast.** `validate_probe_row` checks token IDs, `query_position` range, and the string fields.
6. **Development-only regularization** and the shuffled-label control are unchanged from the existing algorithm.

## Learning curves

`learning_curve(features, labels, families, seed, fractions)` calls `run_linear_probe_with_controls` with
`development_row_fraction`. That keeps `round(fraction * rows)` rows of each development family, chosen with a separate
generator seeded by `[seed, 7919]`. The family draw and control shuffle are unchanged, so the held-out rows match at every
point. A fraction outside (0, 1] raises `ValueError`. Default fraction 1.0 leaves the existing behaviour and random
stream unchanged.

## Stage 3 adapter

`Stage3ResidualAdapter(model)` declares residual-input sites for every layer, but only when the model has an attention
layer. The existing `student_attention_capture.run_student_once_and_capture` is the capture path. Attention
probabilities are not declared, because this adapter does not extract them. A model with no attention layer declares
nothing, so extraction raises “missing capability”. No checkpoint is loaded by the tests. A tiny random model covers the
adapter.

## Limitations

- The shuffled-label control is a single draw. On cluster-structured features a draw can sit well below chance (the
  synthetic fixture gives 0.0). The one-sided flag is therefore evidence only together with the real-minus-control gap.
- Learning curves subsample development rows only. Held-out rows are never subsampled.
- No CLI is provided. Reports are built by calling `build_probe_report` from Python.
- The guard does not stop someone who reads the files directly (see F52).
- No protected or frozen-probe rows, and no real checkpoint, were used. Real-model results are not claimed here.
