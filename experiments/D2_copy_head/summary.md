# D2 copy-head and D1 copy-index probe: results on the shipped student [host]

Checkpoint: `build/S3-T19b/student_best.pt` (read only, no weights written). Config: `train/configs/stage3_final.json`.
Probe data: 402 accepted F65 single-digit pairs (804 sides, 3268 expression-digit queries) over 12 development base
expressions, phrasing 0 only. No F51 probe rows, selection rows or eval rows were read. Every number here is `[host]`.

## Verdicts against the pre-registered thresholds (hypothesis.md, configuration.json)

| Item | Prediction | Result | Verdict |
|---|---|---|---|
| D2, F66 weight-only scorer | self_argmax_rate below 0.5 | 0.0107 (diagonal mean 0.254); single head | not strong |
| D2, O14 attention on probes | pointer_hit_rate below 0.5 | 0.718 over 3268 scored queries; 0 queries without a source | **strong** (threshold 0.5, n >= 50) |
| D1, layers 0 to 3 | copy index weakly readable, margin 0.05 to 0.30 | copy-index margin 0.23 (layer 0), 0.51, 0.46, 0.56 (layers 1 to 3) | prediction not confirmed; kill criterion (margin under 0.05 at all of layers 0 to 3) not met |

**Kill criterion (plan section 7): "strong copy head found: drop E046."** The O14 rule fired, so the criterion is met.
E046 is dropped under the plan. E046-GATE is still in the queue and reads this result; its status was not changed here.

Caveat on the O14 verdict: the F66 view disagrees (0.011), and the head is a single head in one attention layer. The
pre-registered rule says either view alone is enough, so the call stands, but the two views should not be read as
agreeing.

## D2 detail

- O14, head 0, pooled over both sides of every F65 record: pointer-hit rate 0.718 (2348 of 3268); mean source attention mass 0.692.
- Post-hoc (not pre-registered), see `results_posthoc_controls.json`:
  - Uniform attention over the causal prefix gives an expected pointer-hit rate of 0.099 on the same queries.
  - Any prompt digit: the argmax lands on some prompt digit token 0.767 of the time. So the head mostly attends to digits.
  - Given a digit hit, the argmax is on the correct source number 0.937 of the time. Uniform attention over prompt
    digits would give 0.518. So the head is selecting between the two prompt numbers, not just attending to digits.
- F66 (weight-only, excluded: final RMSNorm, other layers' residuals, copy-operator logit boost, q/k/v rounding): the
  OV-to-unembedding self-argmax rate is 0.011. This does not match O14. The gap is consistent with the excluded terms
  carrying the copy signal, but this run does not test that.

## D1 detail (pre-registered, `results_d1_probe.json`, `results.csv`)

10 seeds from 20261112. Each seed holds out 2 of 12 template families. Margin = held-out accuracy minus shuffled-label control.

| Layer (input) | Label | Held-out acc | Control acc | Margin (mean) | Margin per-seed range | Majority rate | Verdict |
|---|---|---|---|---|---|---|---|
| 0 | prompt number | 0.709 | 0.479 | 0.230 | -0.11 to 0.40 | 0.547 | weakly readable |
| 1 | prompt number | 0.998 | 0.487 | 0.511 | 0.16 to 0.74 | 0.547 | strong |
| 2 | prompt number | 0.999 | 0.541 | 0.458 | 0.14 to 0.69 | 0.547 | strong |
| 3 | prompt number | 1.000 | 0.437 | 0.563 | 0.00 to 0.97 | 0.547 | strong |
| 4 | prompt number | 0.999 | 0.508 | 0.492 | 0.01 to 0.96 | 0.547 | strong |
| 5 | prompt number | 0.999 | 0.434 | 0.566 | 0.01 to 0.96 | 0.547 | strong |
| 0 | digit index | 0.887 | 0.516 | 0.371 | 0.15 to 0.65 | 0.495 | strong |
| 1 | digit index | 0.996 | 0.395 | 0.601 | 0.29 to 0.81 | 0.495 | strong |
| 2 | digit index | 0.998 | 0.308 | 0.690 | 0.44 to 0.99 | 0.495 | strong |
| 3 | digit index | 0.998 | 0.422 | 0.576 | 0.40 to 0.68 | 0.495 | strong |
| 4 | digit index | 0.995 | 0.428 | 0.567 | 0.39 to 0.68 | 0.495 | strong |
| 5 | digit index | 0.995 | 0.455 | 0.540 | 0.06 to 0.78 | 0.495 | strong |

Chance: 0.50 for prompt number, 0.33 for digit index. Shuffled-label controls average at chance (0.43 to 0.54 and
0.31 to 0.55). Single-seed controls swing widely (for example 0.97 at layer 3), because two held-out families give a
noisy control. The decision uses the mean over seeds, as pre-registered.

**The D1 result is not evidence of a copy mechanism.** Post-hoc token-identity baseline (`results_posthoc_controls.json`):
a probe on the one-hot identity of the token just before each digit, with the same rows, families, seeds and control,
gives held-out 0.731 and margin 0.225 for prompt number, and held-out 0.899 and margin 0.345 for digit index. Both are
about as high as the layer-0 and layer-1 residual results. The labels track the operator in front of the digit (the first
run copies prompt number 0, the second copies number 1), so a probe can read them without any copy computation.
The shuffled control does not catch this. Layers 1 to 5 do score above the token baseline on prompt number (margins 0.46 to 0.57
against 0.23). The same position and operator-history confound applies to them, because the residual stream encodes
that history too. So this does not isolate a copy computation.

## Limits

- One attention head in one layer (layer 3). "Head copies" here means this head only.
- 12 base expressions, phrasing 0, two-number expressions only. Results may not carry to other phrasings or to three-number expressions.
- The E038 comparison in the hypothesis (layer 3 hits the right digit 72% of the time on right answers) uses a different
  measure and base set; it is not directly comparable to the 0.718 here.
- The F66 score ignores the final norm, the residual stream and the copy operator. The copy operator is not an attention path,
  so D2 cannot measure it. A "no strong copy head" result would not mean "no copying" (hypothesis, Facts).
- The base-expression choice was made by hand before any run and was not checked against eval or selection rows, which
  were not read. Development data only.

## Files

- `configuration.json`: bases, seed, thresholds, read-only flags (committed before the run, `aea6f1e`).
- `source/run_d2_copy_head_diagnostics.py`: pre-registered run. Writes `probes/`, `results.csv`, `results_d1_probe.json`, `results_d2_copy_head.json`.
- `source/posthoc_controls_for_d1_and_o14.py`: post-hoc controls. Writes `results_posthoc_controls.json`. Not pre-registered.
- `results.csv`: pre-registered rows, `[host]`. Post-hoc numbers are in the JSON only.
