# E038 to E041: loop and expression-error editing plan for the E036 student

Status: plan only, nothing run. Written 2026-11-12 after the E036 v2 run finished (17:20Z).
Run after E036 is committed. Every number below is `[host]`, read from `experiments/E036_arithmetic_pivot/`.

## 0. Short version

The original plan (Goodfire sign regimes to locate a `</calc>` loop, a weight-space direction edit, then masked
distillation) does not apply to the v2 student as written:

- The v2 student does not loop: 0/150 replies repeat `</calc>`.
- The teacher's repeats come from the eval mode and an untrained position, not from a reasoning loop.
- The student MLP is top-1 routed ReLU-squared, so the double-negative (gate < 0, up < 0) regime cannot occur.
- The student already runs a trained per-token top-32 mask and uses INT8 codes with a frozen power-of-two shift
  (`PowerOfTwoInt8Linear`), not ternary.

The student's real failures are digit-copy and operator errors. This plan keeps the three-step structure
(locate, edit, recover) and the rules, and points them at those errors.

## 1. Where E036 v2 landed

| Metric (150-row arithmetic eval) | Teacher (S3-T18b) | Student (S3-T19b) |
|---|---|---|
| Valid `<calc>` syntax | 99.3% | 98.7% |
| Expression answer accuracy | 98.0% | 59.3% |
| Replies with 2 or more `</calc>` | 133/150 | 0/150 |
| Old 45-token eval loss | 5.48 | 3.78 (E033 ended at 1.47) |

E036 verdicts to record when committing:

- Syntax at least 90%: holds (98.7%).
- Accuracy at least 80%: falsified (59.3%).
- Old-eval loss within 10%: falsified for the student (3.78 vs 1.47).

Student accuracy by category, with training rows per category in `train/chat_train_45tok.jsonl`:

| Category | Student correct | Training rows |
|---|---|---|
| Unit conversion | 40/40 | 910 |
| Arithmetic | 24/45 | 886 |
| Reverse conversion | 7/25 | 419 |
| Precedence | 1/15 | 204 |
| Word problem | 9/10 | 125 |
| Calc errors | 8/15 | 55 |

Typical failures (digit copy and operator errors, not loops):

```
'convert 90000 milliliters to liters'  -> 9000/1000     (one zero dropped)
'how many yards are in 828 inches'     -> 82*36         (digit dropped, / became *)
'what is 3413 times 8815'              -> 34*813
'what is 263 plus 975'                 -> 263+955       (wrong digit)
'what is 366 minus 771'                -> 366*67        (operator and digit)
'(55+91)/16'                           -> (551+91)/16
```

## 2. Four corrections to the original plan

1. **The student has nothing to fix for loops.** Every student reply has exactly one `</calc>`.
2. **The teacher's loops come from the eval mode.**
   - The arithmetic eval uses `generate_bot_reply_raw_without_calc_injection`, so after `</calc>` the model
     must predict the result itself.
   - That position is never trained: `encode_conversation_with_bot_and_calc_mask` gives injected result digits
     zero loss, and `masked_kl_divergence` in distillation uses the same mask.
   - Separate real runtime mismatch: training sees `</calc>` then `1 6 2`, but the runtime injects the
     standalone encoding of "162", which is `[929, 985, 992, 983]` with an extra `▁` (929).
3. **No double-negative regime in the student.**
   - `SequenceRoutedExpertMLP` computes `relu(up(x))²` on one routed expert, so every activation is zero or
     positive and Q3 cannot occur.
   - The teacher is a Llama (SwiGLU) and does have the four quadrants, but it is not the shipped model.
   - Student analog of the quadrants, three regimes per unit: K kept (h > 0 and in top-32), M active but masked
     (h > 0, outside top-32), C closed (h <= 0).
4. **Mask and quantization already exist.**
   - The student has trained under a per-token top-32 mask since the S3-T17 winner.
   - Layers are `PowerOfTwoInt8Linear`: INT8 codes, power-of-two shift, frozen since iteration 800. Ternary is the
     E035 kernel experiment, not this student.
   - So step 3 becomes "does a different k help", and re-quantization targets INT8 codes at the frozen shift.

Also: all 2,657 active training rows contain `<calc>`, so the old eval was expected to rise. The baseline for
"does not regress" is the v2 checkpoint, not E033.

## 3. What the two papers support

**Goodfire, "Neurons as an Interpretable Basis" (Nov 2026)**

- Quadrants of a SwiGLU unit silu(gate) × up: Q1 gate > 0, up > 0; Q2 gate > 0, up < 0; Q3 gate < 0, up < 0
  (positive via double negative); Q4 gate < 0, up > 0.
- Their top-K mask is computed at inference time and needs no training.
- Patch-back results suggest an aggregate signal, not token-aligned content: reversed activations restored long
  reasoning in 13/17, activations from a different problem in 10/15, a spread-out quarter in 9/17, but a
  contiguous quarter only 1/17.
- Recovery used about 91M SFT tokens and 9M RL tokens. Whether it was masked, the step count, and whether
  distillation was used are not stated. That is about 150x our run size (1,500 x 16 x 128 is about 3M tokens).

**Weight-space programming (Takehi, Teoh, Zhang, Khattab, MIT CSAIL, Nov 2026)**

- Qwen3.5-0.8B: one looping direction written by the MLPs of layers 15 and 19, subtracted from 64 output columns
  per layer (131,072 weights, about 0.016%), found with 50 forward passes on CPU. Looping answers fell from 93% to
  33%.
- Control: Gemma 3 270M rarely looped; its errors were ordinary arithmetic and reasoning errors, and the edit
  approach had nothing to fix.
- Our student is the Gemma case. The method only helps when there is one localized fault, so E038 must show one
  exists before any edit.

## 4. Plan

```
commit E036 (verdicts above)
        |
E038  measure only: v2 checkpoints, 133-row selection split, no training, no edits
  a  loop census ---------- student repeats >= 5%? ---- yes -> original loop branch
  b  regime census (K/M/C)  feeds the shortlist for c
  c  error direction ------ stable AND concentrated? --- yes -> E039 (edit)
  d  inference k sweep ---- +5 rows at some k > 32? ---- yes -> E040a (k distill)
  e  copy check ----------- explains c if c is diffuse
        |
E039, E040 each alone --> E041 combine only the winners
        | nothing passes
        +-> stop; the lever is the copy mechanism or the data, not weight edits
```

### E038: measure only (no training, no weight changes)

Inputs: `build/S3-T19b/student_best.pt`, `build/S3-T18b/teacher_chat.pt`, and the selection split from
`split_selection_rows_out_of_training` (5% of training rows; 0.5714 = 76/133 matches the log, but assert 133).

**E038a. Loop census.**
- Greedy, 45 tokens, both models, three modes: no injection; injection as now (`▁` + digits); injection with the
  leading 929 removed.
- Metric: share of replies with 2 or more `</calc>`.
- Gate: if the student's rate is under 5% in every mode, close the loop branch.

**E038b. Regime census (student).**
- Every expert unit (6 layers x 4 experts x 256), teacher-forced.
- Position classes: `<calc>`, expression digit, operator, bracket, `</calc>`, text after the result.
- For unit i with h_i = up(x)_i: K if h_i > 0 and in top-32; M if h_i > 0 and masked; C if h_i <= 0.
- Contribution: a_i x ||W_down[:, i]|| (for M, the counterfactual value if unmasked).
- Output: K vs M share of output norm per layer and position class; top 20 units at expression-digit positions.

**E038c. Error direction (replaces the loop direction).**
- Teacher-forced. At each expression-digit position, label wrong if argmax != gold token.
- For each layer l, y_l = expert MLP output after the down projection, before the residual add.
  d_l = mean(y_l | wrong) - mean(y_l | right), digit positions only.
- Stability: split rows in half; require cos(d_l^A, d_l^B) >= 0.7.
- Concentration: the top 2 layers hold at least 50% of sum ||d_l||.
- Logit check: adding d_l through the final norm and head raises the wrong token over the gold token at 60% or
  more of wrong positions.
- Shortlist: score_i = (u_hat^T W_down[:, i]) x mean a_i at wrong positions; top 16 per layer.
- Report n. Fewer than 100 wrong digit positions means the direction is unreliable.

**E038d. Inference k sweep (Goodfire patch-back analog).**
- top_k in {16, 24, 32, 48, 64, 128} at inference; selection-split accuracy and bot loss.
- Gate: some k > 32 gains 5 or more rows.
- The student trained under k = 32, so M units may be uncalibrated and larger k may hurt.

**E038e. Copy check.**
- At expression-digit positions: how often layer 3's top attention lands on the matching prompt digit, wrong vs
  right positions; also the `copy_gate` value.
- If wrong positions miss in attention while d_l is diffuse, the fault is copying, not an MLP direction.

Cost: a few teacher-forced and greedy passes over 133 rows, minutes on MPS.

**Draft hypothesis for `experiments/E038_*/hypothesis.md` (commit before running):**
- The student repeats `</calc>` in under 5% of selection replies in all three decode modes. [falsified if >= 5% in any mode]
- The digit-error direction is not localized: split-half cosine < 0.7 or top-2 layers hold < 50% of sum ||d_l||.
  [falsified if both stability and concentration pass]
- On wrong digit positions, layer-3 attention hits the matching prompt digit at least 20 points less often than on
  right positions. [falsified if the gap is under 20 points]

### E039: weight-space edit (one change)

On dequantized codes w = q / 2^s for each column i in shortlist S:

```
w' = w - alpha (u_hat^T w) u_hat
q' = clamp(round(w' * 2^s), -127, 127)     # s is the frozen shift
```

- Sweep: alpha in {0.5, 1.0}, |S| in {8, 16, 32} per layer, top 1 or 2 layers: 12 configs, scored on the
  selection split. Only the winner touches the eval.
- Clamping: removing a direction never increases a column's L2 norm, but single entries can grow. Count clamped
  codes; reject any config that clamps.
- Rounding: an entry changes only if |alpha (u_hat^T w) u_hat_j| x 2^s >= 0.5. Report codes changed as a share of
  4,405,760 parameters, and what remains of u_hat^T w' after rounding.
- Leave the down-projection bias unchanged (editing it is a later, separate variant).
- Integer check: `make -C tests fast` passes; new test: for 20 fixed prompts,
  `reference/stage3_integer_ops.relu_squared_expert` on the edited codes equals the QAT expert output bit for bit.
  Label `[host-int]`.

### E040: k change or recovery distillation (one change)

- **E040a** (only if E038d passed): distill at the winning k. Calculator cost of the expert down projection scales
  with k and the E035 kernels assume 32 active per row; estimate cycles with `compiler/estimate_kernel_cycles.py`
  and label the result an estimate.
- **E040b** (only if E039 helps arithmetic but costs more than 2% on the old eval): recovery distillation from the
  edited checkpoint.
- Settings: `train/distill_stage3_student.py` as is (0.5 KL + 0.5 CE, masked), 300 iterations, 0.25x the E036
  learning rate, shifts frozen, selection every 50 iterations on the 133 rows.
- Track u_hat^T W_down[:, S] per checkpoint. If it grows back past 50% of its pre-edit value, the edit is not
  durable and the fix belongs in the data.

### E041: combine the winners

Apply only steps that passed alone, in order E039 then E040, each with its winning config.

### R1: separate runtime task (not a weight experiment)

- Make the injected result match training tokenization by dropping the leading `▁` (929), in
  `generate_bot_reply_with_calc_runtime` and the runtime code it maps to.
- Test: injecting "162" gives `[985, 992, 983]`.
- Keep separate: it changes every injected-mode number.

## 5. Rules

- Noise: one row is 0.67 points; at 59% the standard error is about 4 points. Compare paired against v2:
  b = rows wrong to right, c = rows right to wrong. Keep a change only if b - c >= 5 and a one-sided sign test
  gives p < 0.1.
- No regression vs v2: 45-token eval loss <= 3.858 (3.782 x 1.02); story validation loss <= 4.239
  (4.1557 x 1.02); syntax at least 98%.
- Select on the 133 rows only. The 150-row arithmetic eval and the old eval run once per final candidate.
- Commit `hypothesis.md` before each experiment, one change per experiment, label `[host]` or `[host-int]`,
  never commit weights.

## 6. Prediction

E038c comes back diffuse and E038e shows attention missing on wrong digits. Errors grow with how many digits must
be copied: 90000 becomes 9000, 3413 becomes 34, unit conversion is 40/40 (one number then a constant), and
precedence is 1/15 despite 204 training rows. That looks like losing count over single-digit tokens, a mechanism
problem rather than one bad direction. The current copy operator (`logits += gate * 1.5 * context_presence`)
raises any token present in the context, not "the next digit in sequence".

If confirmed, the next lever (its own experiment, outside this plan) is a pointer-style copy for digits inside
`<calc>`, or training data with more varied digit lengths.

## Sources

- Goodfire, "Neurons as an Interpretable Basis": https://www.goodfire.com/research/neurons-as-an-interpretable-basis
- Weight-space programming summary (i-SCOOP): https://www.i-scoop.eu/weight-space-programming/
- Towards AI, "AI Just Read and Rewrote the Weights Inside Another AI": https://pub.towardsai.net/ai-just-read-and-rewrote-the-weights-inside-another-ai-f0066af1abec
