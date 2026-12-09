# D2 hypothesis: copy heads and copy-index readability in the shipped Stage 3 student

Status: drafted before any run. Amended once, before any run, to aggregate D1 over 10 seeds (see the D1 bullet
under the protocol). Nothing in this folder has been measured. Tools are built and tested on small
examples only. No D1 or D2 run has been made.

Labels: `[paper]` = taken from a published or blog source (plan section 2, source 08 for D2). `[v2]` = carried over from
the v2 plan. `[mine]` = my own choice or starting guess; fixed here before any run and not to be tuned afterwards.

## Facts from the code (checked, not hypotheses)

- The shipped config (`train/configs/stage3_final.json`) has one attention layer, at mixer index 3 (`layer_types` is
  `mingru, mingru, mingru, attn, mingru, mingru`). That is layer 3 in E038's sense.
- That attention layer has one head. Q, K and V project to `kv_dim` = 64 and are not split into heads. So "for each
  head" means exactly one head here. Every head-level result below is about this single head.
- `use_copy_operator` is true. The model adds a weight-free copy boost, `gate * 1.5 * context_presence`, to the logits
  of tokens already seen. This is not an attention path. A model can copy through it with no attention head at all.
  D2 therefore cannot measure the operator. A "no strong copy head" result does not mean "no copying".
- The output head is class-factored: logit[v] = class_head(h)[v // 32] + token_head(h)[v], with vocabulary 1024.
- Weights are INT8 power-of-two QAT. The weight-only scorer uses the deployed effective weights, codes / 2^shift. [mine]
- The final RMSNorm sits before the heads. The weight-only scorer ignores it, and so ignores the residual stream's
  other contributions (the mingru and MoE layers). [mine]

## Ideas under test

1. `[paper: 08]` Attention on self-written probes can be read when weight reading fails. D2.1 writes prompt pairs
   that differ in exactly one digit of one prompt number (F65), and measures where the head attends at each
   expression digit (O14).
2. `[paper: 08]` Copy heads can be found from weights alone by composing the embedding, the OV circuit and the
   unembedding. D2.2 ranks heads by how often a token maps to itself (F66).
3. `[v2]` E038 found that layer-3 attention hits the right prompt digit at 31% of wrong positions and 72% of right
   ones. D2 is compared against that finding.
4. `[v2]` D1: a logistic probe per residual layer, for the copy index (which prompt number is copied) and the digit
   index (which digit within the number), with a held-out split by template family and a shuffled-label control.
5. `[mine]` Source sets are run-level. An expression digit run is copied from a prompt digit run (F63 candidate sets),
   and attention to any digit of a candidate run counts as a pointer hit. This matches O14's rule for repeated
   numbers.
6. `[mine]` Query convention. The digit at expression index d is predicted from the query at index d - 1. This is the
   same convention E038 uses for its layer-3 proxy.
7. `[mine]` Thresholds, set before any run:
   - Strong copy head: F66 self_argmax_rate >= 0.5, OR O14 pointer_hit_rate >= 0.5 over at least 50 scored queries.
     A head is called strong if either view meets its threshold. Either view alone is enough, because the plan says
     a head copying in either view is what matters.
   - Weakly readable copy index (D1): the mean over 10 seeds of (real held-out accuracy minus shuffled-label control
     accuracy) is 0.05 to 0.30, and the real held-out accuracy also exceeds the majority-class rate. A mean margin above
     0.30 is strong, and it contradicts the prediction below.

## Predictions and kill criterion (plan section 7)

| Item | Prediction | Kill / reject |
|---|---|---|
| D1, layers 0 to 3 | copy index weakly readable before layer 3 (margin in 0.05 to 0.30) | margin under 0.05 at every layer 0 to 3: no readable copy index before layer 3 |
| D2, F66 and O14 | no strong copy head | any strong head found: drop E046 (plan: E046 runs only if D2 shows no head copies, or E041b fails) |

Expected numbers, `[mine]` starting guesses: F66 self_argmax_rate for the single head below 0.5. O14 pointer-hit
rate below 0.5. These are guesses to test, not claims.

## Protocol

- Checkpoint: `build/S3-T19b/student_best.pt`, shipped, read-only. Loaded in eval mode under `no_grad`. No weights are
  written and no training is run.
- Probe data: single-digit pairs from F65 over base expressions chosen and listed in `configuration.json` before the
  run. Development data only. D2 never reads the F51 probe rows, never reads the 133 selection rows, and never reads
  the 150-row eval. It only imports the phrasing list from `probe_split.py`. The probe split is read-only for selection.
- Scoring: F66 is weight-only and needs no data. O14 scores the head at every expression digit with a non-empty
  source set. Counts of queries scored and queries without sources are reported next to every rate.
- D1: features are the residual-stream input to each layer at the query position. Labels are (source prompt run
  index, digit index within the expression literal). Template family is the base expression. Two families are held
  out. The regularization is picked on development families only. The shuffled-label control uses the same
  regularization. The base seed is fixed in `configuration.json`, and the plan runs 10 consecutive seeds from it.
  Each seed picks its own held-out families, and its shuffled-label control spreads widely: on a synthetic check with 80
  held-out rows the control ran from 0.00 to 0.64 across 40 seeds (mean 0.19). So one seed cannot support a margin
  threshold, and the decision uses the mean over seeds.
- No threshold, base expression or seed is changed after a result is seen. If a tool fails its acceptance test, its
  output is not used for a decision.
- Labels on every number: `[host]`. No calculator numbers are involved.
