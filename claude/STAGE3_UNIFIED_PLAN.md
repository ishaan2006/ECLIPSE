# Stage 3 unified plan (v3): v2 plan + E038 outcome + 14 new sources + observatory tools

Status: plan only. Written 2026-11-12, tooling section added the same day. Supersedes the experiment order in `STAGE3_RESEARCH_PLAN.md` (v2) and
`E038_edit_plan.md`. Those two stay in the project unchanged as history. The rules in section 6 are theirs plus
a few additions.

Legend for every line that makes a claim:
- `[v2]` carried over from `STAGE3_RESEARCH_PLAN.md` or `E038_edit_plan.md`.
- `[paper: NN]` a technique or number taken from source NN in the table in section 2.
- `[mine]` my own design choice or default. Not a claim from any paper. Treat the numbers as starting guesses.
- `[host]` / `[host-int]` measurement labels, as before.

## 0. Short version

E036 student: 59.3% vs teacher 98.0% on the 150-row eval. 61 student failures:

| Class | Rows | Meaning |
|---|---:|---|
| A | 41 | digit-copy error only (`351+90` for `351+905`) |
| B | 12 | copy error plus wrong operator or shape |
| D | 6 | numbers legal, operator or direction wrong |
| Syntax | 2 | broken expression |

E038 closed weight edits: the error direction is diffuse, and layer-3 attention hits the right prompt digit at
31% of wrong positions versus 72% of right ones. So the fault is the copy mechanism, not one bad direction.

The 14 new sources add four ideas the v2 plan did not have:

1. **Harness first, weights second** (SIA, blog, WeightLoop). Fix class A with the runtime (E039) and measure
   the rest only after that. This was already v2's first step. The new sources agree and add runtime invariants.
2. **On-policy distillation.** Train on the student's own mistakes with the teacher scoring them (Sleep, aTTT,
   QueST). v2 only had off-policy distillation plus error-gated loss.
3. **A held-out probe split** separate from the 133 selection rows (Survey, SIA, blog). v2 selects and gates on
   the same 133 rows for many experiments, which invites overfitting to them.
4. **A search layer over experiments**, not just a fixed order: an archive of recipes with novelty pressure,
   PUCT-style selection, plateau forks (Search over Self-Edit, TTT-Discover, SIA).

```
E038 done: copy misses, direction diffuse
   |
E039a  build probe split + baseline in shipped mode            [mine]
   |
E039   constrained <calc> decoding (runtime)                   [v2]
   |         becomes the shipped decode mode if kept
D1     linear probe: is copy index readable?                   [v2]
D2     attention-on-probes + weight-only copy-head finder      [paper: 08]
   |
E045   copy-scalar sweep with no-op guard                      [paper: 09]
   |
E040a  error-gated loss                                        [v2]
E040b  repetition/novelty token weights                        [paper: 06]
E040c  on-policy GKD with edit-distance reward                 [paper: 13]
E040d  Muon / M3 optimizer swap                                [paper: 12]
   |   (each alone from the same checkpoint; keep winners)
E041   slot tokens (conditional)                               [v2]
E041b  pointer-supervision auxiliary loss                      [mine]
E046   delta-rule keyed copy memory (architecture, gated)      [paper: 11]
   |
E042   verified dreaming rounds, with neighborhood dreaming    [v2 + paper: 07, 03, 01]
E043   trunk-branch mixture + soup, frequency-split tiers      [v2 + paper: 12]
E044   Dust integer-exact polish (gated)                       [v2]
   |
E047   wild-probe audit of the final candidate                 [mine]
R1'    train context matches runtime injection                 [v2]
```

## 1. Ground truth (do not re-derive)

| Fact | Value | Source |
|---|---|---|
| Student | 4.4M params, INT8 QAT with power-of-two shifts, top-1 routed ReLU² MoE (6 layers x 4 experts x 256), per-token top-32 mask, 32x32 vocab | [v2] |
| Eval, 150 rows | student 59.3%, teacher 98.0%, syntax 98.7% | [v2] `[host]` |
| Selection rows | 133, student 76/133 (57.1%) | [v2] `[host]` |
| By category (student) | unit conversion 40/40, arithmetic 24/45, reverse conversion 7/25, precedence 1/15, word problem 9/10, calc errors 8/15 | [v2] |
| k sweep | k=32 best; k=48 drops to 53/133 | [v2] E038d |
| Loops | 0/133 in shipped mode; 7/133 only when the leading 929 is stripped | [v2] |
| Class A alone fixed | eval up to 130/150 (86.7%) | [v2] |
| Training rows | 2,657 with `<calc>` | [v2] |
| No-regression limits | 45-token loss <= 3.858, story <= 4.239, syntax >= 98% | [v2] |
| Baseline reproduced on Colab T4 | selection 133 rows, `calc_answer_accuracy` 0.5714 (76/133), syntax 0.970, bot-token loss 0.304 | `[host]`, Colab run 2026-11-12 |

## 2. All 14 sources: what we take, what we skip

I read the main method and results sections of every paper. The long appendices of the 44 to 72 page papers
(TTT-Discover, Nested Learning, Survey, Sleep) were skimmed or skipped. The blog was read fully.

| # | Source | Take (what, and where it lands) | Skip |
|---|---|---|---|
| 01 | SEAL (arXiv 2506.10943) | ReST-EM style loop: sample candidates, keep only those that verifiably help, fine-tune on the keepers, repeat. Lands in E042 as the keep-or-drop rule. Also: gains saturate after a couple of iterations, so cap rounds. | The self-edit generation format, LoRA per-edit updates |
| 02 | Search over Self-Edit Strategies (2601.14532) | Keep an archive of recipes (data mix, loss variant, lr) with a novelty penalty so the search does not collapse to one recipe. Lands in A2 and E043. | Their RL training of the strategy generator |
| 03 | Test-time MASS (2603.03524) | Pick which dreamed examples to train on by gradient alignment with the failing rows, not by loss alone. A cheap version ("MASS-lite") lands in E042 step 3. | Full influence computation over large data |
| 04 | TTT-Discover (2601.16175) | (a) Entropic objective with adaptive beta: weight rewards by a softmax whose temperature is set to hit a KL budget, so rare high scores dominate. Lands in E040b as the per-bucket weight. (b) PUCT-style selection of which bucket or archived recipe to expand. Lands in A2. | Their RL loop and compute scale |
| 05 | SIA, harness and weights (2605.27276) | Improve the harness before the weights, add runtime invariants (checks that must always hold). Lands in E039, E047 and A2. | Their agent benchmark setup |
| 06 | aTTT (2607.03441) | (a) Down-weight tokens in n-grams already seen in earlier updates, keep novel tokens at full weight. Lands in E040b. (b) A Jaccard-overlap stuck detector on consecutive updates. Lands in A2. (c) A KL drift guard against the incumbent. Lands in the rules. | Agentic multi-turn environment |
| 07 | QueST (2605.13369) | Instance-conditioned dreaming: for each failing prompt, generate a neighborhood of variants (same shape, other digits, other phrasing) and train on that neighborhood. Lands in E042 step 1. | Query-time adaptation at inference (we ship fixed weights) |
| 08 | Sparks of Weight-Space Programming (blog) | (a) Concentrated vs distributed faults: edits work when the fault is concentrated. E038 says ours is distributed, so no edit. (b) Reading weights failed, but reading attention on self-written probes worked. Lands in D2. (c) Copy heads can be found from weights alone by composition. Lands in D2. (d) Budget matters: 10/25/50 columns gave 12.3/14.1/48.1 on MATH-500, a cliff. Lands in the rule that any edit sweep must include a budget ladder. | Qwen/Gemma specifics. Note Gemma 270M could not be improved (6.8 to about 7.0), which is our situation |
| 09 | WeightLoop (2611.07319) | Edit only a small bounded interface; include a no-op option and require the edit to beat the no-op. Lands in E045 (copy-scalar sweep including scalar = current value as the no-op). | Their meta-learning wrapper |
| 10 | WSP image restoration (2611.04268) | Same taxonomy as 08: concentrated vs distributed; sandbox budgets for any self-modification loop. Lands in A2 budgets. | Diffusion models |
| 11 | Self-Referential Weight Matrix (2202.05780) | Delta-rule fast weights: write key-value pairs into a matrix during the forward pass, read by key. Lands in E046 as keyed copy memory for prompt numbers. | The self-modification of the weight matrix itself |
| 12 | Nested Learning / Hope (2512.24695) | (a) Continuum memory: parameter groups updated at different frequencies. Lands in E043 as lr tiers by layer. (b) M3 (multi-scale momentum Muon) and Muon as optimizer options. Lands in E040d. | The Hope architecture itself |
| 13 | Language Models Need Sleep (2606.03979) | (a) GKD: mix on-policy student samples with teacher targets. (b) Reward from edit distance between student and reference output. (c) Dream with a random expert chosen per MoE router. (d) Select dreams by whether a short fine-tune helps. Lands in E040c and E042. | Knowledge seeding for new facts |
| 14 | Survey on Recursive Self-Improvement (2607.07663) | Verification hierarchy (cheap checks first, expensive last), four monitors (see A2), and on-policy self-distillation as a recognised family. Lands in A2 and E040c. | Taxonomy sections |

Earlier sources already absorbed in v2 (ICL circuit, MAEM, weight-space programming audit, LLM Zoo,
Internalizer, MemDream, AIDE2, Dust, LaLa-World, natural schemers) keep their roles; see v2 section 1.

## 3. Principles (what the new papers changed)

1. **Shipped mode only** [v2, strengthened by 05, 14]. A number counts only in the decode mode that ships.
2. **Verify with forward passes, never with a story** [v2, 08]. Reading attention or weights suggests a
   hypothesis. Only a controlled forward pass confirms it.
3. **Two splits, not one** [mine, motivated by 05, 14]. The 133 selection rows pick candidates. A new
   probe split (E039a) is used only for monitors and stuck detection. The 150-row eval is read once per final
   candidate, as before.
4. **Replay and soft decay** [v2: 04 MAEM, MemDream]. At least 70% replay. Buckets already at 100% are
   down-weighted, never dropped.
5. **Stop early** [paper: 01, MemDream]. Two to three accepted rounds, then stop.
6. **One change per experiment** [v2]. E040a to E040d are four separate experiments, each alone from the same
   checkpoint. Only winners combine.

## 4. Experiments

Common to all: commit `hypothesis.md` first, select on the 133 rows, paired b/c against the incumbent in the
same decode mode, keep only if b - c >= 5 with one-sided sign test p < 0.1, size-matched random control for any
intervention, never commit weights.

### E039a: probe split and baseline [mine]

- Build a probe set of about 200 prompts that do not appear in train, the 133 selection rows, or the 150 eval.
  Same generator, but with wider digit lengths (1 to 6), all operators and new phrasing arms.
- Label each probe with the failure class (A, B, D, syntax) using the evaluator in
  `reference/stage3_calc_evaluator.py`.
- Use: monitors (A2), stuck detection, and E047. Never for selecting a checkpoint.
- Output: baseline v2 accuracy on the probe set per class and per digit length.
- Tools: F51 (probe split builder), F52 (split access guard). See section 5b.

### E039: constrained `<calc>` decoding [v2, with 05's invariant framing]

Rule, inside `<calc>` only: numbers may be only those the user typed or known constants. Spec, worked examples,
the constant list and the calculator cost note are exactly as in v2 section 2 "E039". New in v3:

- Runtime invariant [paper: 05]: log every fallback to unconstrained decoding and assert the fallback rate on the
  133 rows and on the probe split. A fallback rate above 5% means the constraint is hiding a different bug.
- Report class A rows fixed, and rows that moved to class B or D (the constraint can only reveal them).

Gate and prediction as in v2: b - c >= 5, selection about 100 to 110/133.
Tools: O25 (constrained decoding simulator), F57 and F58 (allowed-set stepper, fallback browser).

### D1: linear probe for copy features [v2]

Unchanged. Logistic probes per layer for which prompt number is being copied and which digit index. Held-out
split and shuffled-label control.

### D2: attention on self-written probes, and a weight-only copy-head finder [paper: 08]

Two cheap diagnostics, no training:

1. **Attention-on-probes.** Write probes that differ in exactly one digit of one prompt number. For each head,
   record where attention goes at each expression-digit position. This is the blog's working method
   (weight reading failed, probe reading worked).
2. **Weight-only copy-head finder.** For each layer and head, compose the embedding, the OV circuit and the
   unembedding, and rank heads by how strongly they map a token to itself. Compare the ranking against D2.1 and
   against the E038e layer-3 finding.

Use: decides whether E046 (keyed memory) is worth its cost. If no head copies in either view, the mechanism is
missing and E046 and E041 rise in priority. If a head copies but misses on long numbers, E041b is the cheaper
fix.
Tools: F65 (single-digit probe writer), F66 (weight-only copy-head scorer), O14 (attention view), O63 (copy-source aligner).

### E045: copy-scalar sweep with a no-op guard [paper: 09]

The copy operator is `logits += gate * 1.5 * context_presence` [v2]. The scalar 1.5 is a bounded interface.

- Sweep the scalar in {0.5, 1.0, 1.5 (no-op), 2.0, 3.0} at inference, no training.
- The no-op (1.5) must be in the sweep. A variant is kept only if it beats the no-op by the standard gate.
- Also report whether the best scalar changes with digit length (budget cliff warning from 08: edits can
  show nothing and then jump).
- Prediction [mine]: little or no gain, because E038e showed the gate is about 0.95 to 0.99 everywhere and does
  not discriminate. Run it because it costs minutes.
- Tools: F67 (budget ladder runner, which always includes the no-op).

### E040a to E040d: one loss or optimizer change each

All from the v2 checkpoint, 300 iterations at 0.25x the E036 learning rate, shifts frozen, selection every 50
iterations on the 133 rows, shipped decode mode.

**E040a error-gated loss** [v2, Internalizer]. `L' = L + lambda * CE[tokens where student argmax != target]`,
lambda in {0.5, 1.0}.

**E040b repetition and novelty token weights** [paper: 06 and 04, adapted by me].
- From aTTT: a token inside an n-gram that appeared in the batch's previous updates gets a lower weight; novel
  n-grams stay at 1.0. Worked example [mine, my arithmetic]: with weight 1/(1+f) where f is how often the
  n-gram appeared before, f=0,1,3,10 gives 1.0, 0.5, 0.25, 0.09 (floor at 0.2 or 0.05, to be chosen on
  the 133 rows).
- From TTT-Discover: per-bucket weights from a softmax over bucket error counts, with the temperature set so the
  weight distribution hits a fixed KL budget from uniform. `[mine]` default: KL budget = ln 2. Worked example
  [mine, computed]: 8 buckets with errors `[0,0,0,0,1,0,3,0]` give beta about 0.87 and weights about
  `[0.37 x5, 0.87, 4.93]` (mean 1.0), so the worst bucket gets about 5x weight and clean buckets about 0.37x.
- Why it fits us: the training set is template data, so many rows repeat the same n-grams (`<calc>`, operators),
  which is exactly what 06's weights damp. Prediction [mine]: small gain, mostly on classes B and D.
- Tools: O74 (token weight inspector), O75 (bucket weight calculator).

**E040c on-policy GKD with an edit-distance reward** [paper: 13, 14, 07].
- Each step: sample the student's own reply to a training prompt (shipped mode), and let the teacher score those
  tokens (reverse-KL on the student's rollout), mixed with the usual off-policy rows at a ratio lambda.
- Reward for selecting rollouts: 1 - Levenshtein(student expression, gold expression) / max length
  [paper: 13 uses an edit-distance reward; the exact normalisation is mine]. Worked example [mine, computed]:
  `351+90` against `351+905` has distance 1, reward 0.857; `66+34` against the correct `66+34` gets 1.0;
  a fully wrong expression of distance 6 gets 0.143.
- Random-expert dreaming [paper: 13]: during student sampling, choose a random expert per layer with
  probability p, to diversify rollouts. `[mine]` start p = 0.1.
- lambda in {0.3, 0.6} `[mine]`.
- Why: this is the biggest gap in v2. All v2 training is off-policy, so the student never trains on its own
  digit-drop errors. Prediction [mine]: the largest of the four E040 gains, 5 to 12 selection rows, partly
  overlapping E039.
- Tools: F76 (on-policy rollout viewer), F78 (rollout diversity meter), F77 (on/off-policy mix meter).

**E040d optimizer swap** [paper: 12]. Replace the current optimizer with Muon, then M3, one at a time, same
schedule. Muon applies to 2D weights only. Risk [mine]: the frozen power-of-two shifts and INT8 clamp may
interact badly with orthogonalised updates, so watch the clamp count. Prediction: neutral; run only if
E040a to E040c leave budget.
Tools: F79 (optimizer comparison panel), F80 (INT8 clamp tracker).

### E041: slot tokens [v2]

Unchanged, conditional: only if after E039 copy errors still cost at least 5 selection rows, or the token saving
is wanted. Precondition from D1 and D2.
Tools: F70 (slot-token rewrite previewer), F71 (piece usage stats).

### E041b: pointer-supervision auxiliary loss [mine]

- Motivation: E038e found layer-3 attention misses the matching prompt digit on wrong positions (31% vs 72%).
  Nothing in the current loss tells the attention where to look.
- Add a small auxiliary loss at expression-digit positions: cross-entropy of layer-3 attention over prompt
  positions against the known source position (the prompt digit being copied). Weight 0.1 `[mine]`.
- The source positions come from a deterministic parse of the training rows, no model needed.
- Control: same loss on shuffled source positions.
- Not from any paper. It is motivated by the ICL circuit result (v2: 2611.05344) that the gate formed only
  when training penalised retrieval, and by the E038e measurement.
- Tools: F68 (pointer-supervision preview), F69 (shuffled-target control generator).

### E046: delta-rule keyed copy memory (architecture, gated) [paper: 11]

- Idea: a small fast-weight matrix written during the forward pass. At each prompt number token, write
  (key = digit index within the number plus number index, value = digit embedding) with a delta-rule update.
  At each expression-digit position, read by the key the model computes.
- Gate: run only if D2 shows no head copies, or E041b fails. Cost: new layer, new integer reference, new
  kernel on the calculator. Estimate cycles with `compiler/estimate_kernel_cycles.py` first and label the
  result an estimate.
- Prediction [mine]: high ceiling on class A, high engineering cost. It is the last resort before E041.
- Tools: F72 (keyed memory simulator, offline ceiling estimate before any kernel work).

### E042: verified dreaming curriculum [v2, extended]

Round structure as in v2 section 2 "E042". New in v3:

1. **Neighborhood dreaming** [paper: 07]. For each failing probe, generate 5 to 10 variants from the generator:
   same operator and shape, different numbers, one more or fewer digit, other phrasing arm.
2. **Dream with a random expert** [paper: 13] for half of the student's samples.
3. **Gradient-alignment selection (MASS-lite)** [paper: 03, simplified by me]. For each candidate batch, take the
   gradient on a small head or the final layer only, and keep batches whose gradient has the highest cosine with
   the mean gradient on the current failing selection-loss tokens. Cheaper than the v2 50-iteration trial;
   run the 50-iteration trial only on the top candidates.
4. **ReST-EM rule** [paper: 01]. Keep only dream rows whose answers are verified by the evaluator and whose
   inclusion improved the held-out selection loss in the trial.
5. **Soft decay and stop** as in v2 (buckets at 100% x0.2, 2 to 3 accepted rounds).
6. Replay >= 70% [v2].

Tools for this experiment are in section 5b, "Dreaming set". Build them before the first round.

### E043: trunk-branch mixture and soup [v2, extended]

As in v2, plus two additions:
- **Frequency tiers** [paper: 12, adapted by me]. Branches may differ in per-layer learning rate: early layers
  0.5x, late layers 1.0x. This is my reading of "update different parts at different frequencies" and not the
  paper's exact scheme. Report it as its own branch arm.
- **Archive and novelty** [paper: 02]. Keep every branch recipe in an archive with its selection score; when
  choosing the next branch, prefer recipes far from existing ones in mix space (novelty), then use the quadratic
  fit from v2 on the whole archive.
- Tools: O39 (checkpoint interpolation and soup evaluator), F89 (branch tree view), F90 (quadratic mixture fit), F91 (recipe archive), F92 (branch alignment matrix), F93 (per-layer learning-rate tier configurator).

### E044: Dust polish [v2]

Unchanged. Gate: skip unless the gap between QAT forward (`[host]`) and integer reference (`[host-int]`) on the
133 rows is at least 3 rows.
Tools: O41 (integer parity diff), O42 (QAT vs integer accuracy gap).

### E047: wild-probe audit of the final candidate [mine]

- Run the final candidate and the v2 student on the E039a probe split in shipped mode.
- Report per class and per digit length. Require no class to fall more than 2 points below v2.
- Purpose: the 133 rows have been used for selection many times. A candidate that improved there but
  fell on the probe split is overfit to the selection rows (the "natural schemers" failure in v2).
- Not read for selection. One read per final candidate.
- Tools: F52 (guard, so only E047 and monitors read the probe split), F53 (wild-probe audit report), F54 (overfit monitor).

### R1': training context matches runtime injection [v2]

Unchanged.
Tools: O33 (train/runtime tokenization parity), F96 (injection parity diff for training data).

## 5. Agent-loop upgrades

### A1. Dream pass over `agent_state/` [v2]

Unchanged: probe with rule-based questions, diagnose with the buried / scattered / redundant / noisy grid, never
delete, demote, at most 3 rounds, STATE.md at most 200 lines.

### A2. Harness rules (AIDE2 plus new sources)

From v2: root-cause before fix, bounded context, failure memory when at least 15% of recent runs crash, plateau
fork after 5 experiments without a gain, public/private split.

New:
- **Stuck detector** [paper: 06]. Compare each new experiment's `hypothesis.md` with the previous three using
  word-level Jaccard overlap. Above 0.7 `[mine]` for two consecutive experiments: force a different strategy arm.
- **Archive with novelty** [paper: 02] and **PUCT selection** [paper: 04]. Arms: decoding, loss, data,
  optimizer, architecture. Score each arm by its past accepted gains plus an exploration bonus that shrinks with
  tries. Choose the arm with the highest score.
- **Four monitors** [paper: 14, my mapping to our setting]:

| Monitor | What it watches | Trip condition [mine] |
|---|---|---|
| Overfit | selection gain vs probe-split change | selection up, probe down by 2 or more points |
| Reward hacking | fallback rate (E039), clamp count, rows that go right only in one decode mode | fallback above 5%, or any clamp |
| Drift | KL from incumbent on 45-token eval and story eval [paper: 06] | loss above the no-regression limits |
| Stagnation | no accepted experiment in 5 runs | fork under another arm |

- **Verification hierarchy** [paper: 14]. Order of checks: unit tests and golden vectors, then selection rows,
  then probe split, then the 150-row eval, then CEmu. Cheaper checks run first and can veto.
- **Sandbox budgets** [paper: 10]. Each session has a wall-clock and a compute cap, a maximum number of
  experiments and no write access outside `experiments/<id>/` and `agent_state/`.
- Tools: O48 (hypothesis stamping), O47 (eval lockout ledger), F98 (experiment DAG view), F101 (prediction scoreboard), F102 (Jaccard stuck detector), F104 (four-monitor panel), F105 (sandbox budget meter), F109 (claim checker for plan docs), F110 (verification hierarchy runner).

### A3. Kernel proxy check [v2]

Unchanged.
Tools: F111 (CEmu full-model token timing), F113 (on-device replay).

## 5b. Observatory tools: what to build, and when

Source lists: O# is the numbered item in the 50-feature observatory list (sections A to F). F# is the numbered
item in the 75-feature list (numbered 51 to 125). Where the two lists overlap, build one version. Only the
items below are in scope. The rest stay unbuilt until a result asks for them.

Every tool is a read-only diagnostic or a gate. None changes weights.

### Dreaming set (before E042's first round)

Build first, in this order:

| Tool | What it does | Why it is needed for E042 |
|---|---|---|
| O3 per-position labels | every token: right/wrong, gold, predicted, logit margin, position class | input to every bucket and class count |
| O2 auto failure classifier | sorts rows into A, B, D, syntax | defines the buckets dreams target |
| O8 training-coverage lookup | counts training rows matching a failing prompt's template, operator and digit lengths | tells a data gap apart from a mechanism gap |
| O46 paired gate calculator | b, c, sign-test p, no-regression checks | the gate every round is judged by |
| O47 eval lockout ledger | 150-row eval readable once per final candidate; tool enforces it | keeps dreams from tuning on the eval |
| F51 probe split builder | about 200 held-out prompts, removed from train, selection and eval | the monitor split (section 3, principle 3) |
| F52 split access guard | selection tools refuse to read the probe split | keeps E039a read-only for selection |
| O38 verified dream generator | dream rows with evaluator-checked answers, replay >= 70% enforced | the E042 data source |
| F88 evaluator fuzzer | checks `stage3_calc_evaluator` against an independent big-int evaluator | no dream can teach a wrong answer |
| F83 neighborhood generator | variants of a failing row, each verified | E042 step 1 (same tool as O38's variants; build once) |
| F87 dream trial runner | 50-iteration trial per candidate batch, keeps top 30% | E042 step 4 trial |
| F84 dream round ledger | rows accepted, buckets before and after, replay check | records each round's outcome |
| F86 round stop advisor | flags a round with no bucket gain, and 3 rounds | enforces principle 5 |
| F125 teacher failure and confidence browser | teacher's eval misses, and low-margin teacher targets | filters bad targets out of dream data |
| F63 copy-source aligner | maps each expression digit to its source prompt digit | verifies that a dream row copies from the right source |
| O36 forgetting tracker | accuracy per category across checkpoints | catches regressions (45-token and story limits) |
| O35 per-token learning curves | fixed probe set scored at every checkpoint | shows which tokens a round teaches |

### Before E039 (the runtime test)

| Tool | Use |
|---|---|
| O26 oracle-copy ceiling | forces correct digits; measures the best case. Run first, because it tests whether E039 can help at all |
| O25 constrained decoding simulator | the E039 test itself, with fallback logging |
| F57 allowed-set stepper, F58 fallback browser | show each constrained step and each fallback (the 5% invariant) |
| O1 failure browser | every failing row with a token diff, for manual review |

### Before E040 (training objectives)

| Tool | Use |
|---|---|
| O32 loss-mask visualizer | shows which tokens get loss; checks the 929 issue is not repeated |
| O33 train/runtime tokenization parity | training encoding vs runtime injection, side by side |
| O40 noise floor tool | reruns seeds so each E040 gain is judged against replicate noise |
| F80 INT8 clamp tracker | early warning for optimizer and soup problems (E040d) |
| F118 per-row history ledger | right or wrong per row, per checkpoint |
| F119 flip-flop row flagger | rows that change across seed replicates; reports gates with and without them |

### Diagnostics for D1, D2 and E046 gate

| Tool | Use |
|---|---|
| O14 attention view | per-head attention at digit positions with a pointer-hit rate |
| F65 single-digit probe writer | builds one-digit-difference probe pairs (D2.1) |
| F66 weight-only copy-head scorer | ranks heads from weights alone (D2.2) |
| O63 / F63 copy-source aligner | source mapping used by the others |

### Ongoing hygiene (agent loop)

| Tool | Use |
|---|---|
| F98 experiment DAG view | experiments, gates and blocked-by links, from the results files |
| F101 prediction scoreboard | predicted vs actual per experiment; calibration over time |
| F109 claim checker | links every number in a plan doc to a results file |
| O50 `explain` command | bounded answers for agents, e.g. the margin split and patch result for one row |

### Not in scope yet

Keep these unbuilt unless a named result asks for them: O10 to O13 and O15 to O24 (logit attribution, patching,
knockout, steering, saliency, router-on-errors, divergence, margin calibration), O27 to O31 (decode-mode axis,
inference knob sweep, weight-edit tools), O42 to O45 (except O42 for E044), O53 (wild-probe audit report
variants), F41 to F47 (kernel and runtime tools beyond the gates above), F94 to F97 (Dust cost and reward
traces), F111 to F115 (calculator tools), and the rest of the Q and P lists.

### Build order (across all experiments)

1. Before E039: O3, O2, O1, O46, O47, O48, F51, F52, O26, O25.
2. Before E040: O32, O33, O36, O35, O40, F80, F118, F119.
3. Before E042: O8, O38, F88, F83, F87, F84, F86, F125, F63.
4. Ongoing: F98, F101, F109, O50.

Each tool gets a pass/fail acceptance test in its own spec before it is used for a gate. A tool that fails its
test is not used for any decision.

## 6. Rules

Carried from v2: paired b - c >= 5 with p < 0.1; no-regression limits; select on 133 rows only; one change per
experiment; labels; never commit weights; shipped decode mode only; size-matched random controls; at least 70%
replay.

Added:
1. **Budget ladder.** Any intervention with a size knob (columns edited, scalar, tier ratio) is run at three or
   more settings. Results can jump instead of rising smoothly (08).
2. **No-op baseline.** Any bounded edit includes the do-nothing setting (09).
3. **Probe split is read-only for selection.** It feeds monitors and E047 only.
4. **Drift guard.** Candidates must also keep KL from the incumbent below a fixed threshold `[mine]`: start with
   the same 45-token and story limits already in force, and add a KL check only if a candidate passes those
   but changes outputs on a large share of rows.
5. **Label provenance.** Hypothesis files must tag each idea `[paper]`, `[mine]` or `[v2]`, so later readers do
   not mistake a guess for a published result.
6. **Tools are gated too.** A tool used for a decision must pass its own acceptance test first (section 5b).

## 7. Predictions and kill criteria

| Experiment | Prediction | Kill criterion |
|---|---|---|
| E039 | selection 100 to 110/133 [v2] | b - c < 5 |
| D1 / D2 | copy index weakly readable before layer 3; no strong copy head | strong copy head found: drop E046 |
| E045 | no gain | no-op wins: close |
| E040a | 3 to 8 rows, overlaps E039 | b - c < 5 after E039 |
| E040b | small gain on B and D | b - c < 5 |
| E040c | largest E040 gain, 5 to 12 rows [mine] | b - c < 5, or probe split drops |
| E040d | neutral | any clamp or loss limit breach |
| E041b | helps if E038e mechanism is right | shuffled-label control matches it |
| E046 | high class A ceiling | cycle estimate too high, or E041b already closes the gap |
| E042 | fixes most reverse-conversion direction errors in 2 rounds; precedence stays residual [v2] | no bucket improves after a round |
| E043 | small gain from soup | replicate noise floor larger than the gain |
| E044 | skipped (gap < 3 rows) [v2] | |
| E047 | no class drops more than 2 points | a class drops 2 or more: reject the candidate |

## 8. Open decisions for you

1. How large the probe split should be (200 is my default; larger is safer but costs generator time).
2. Whether you accept E046 as a possible architecture change at all, given it needs a new kernel.
3. Whether the teacher may be refreshed for on-policy GKD (E040c needs teacher forward passes on student
   samples; it needs no teacher training).
4. Whether Claude-written training data (allowed in your notes) should seed the new phrasing arms in E042, or
   whether the generator's paraphrase lists are enough.
5. Whether to build the full dreaming set (section 5b) before E039, or only after E039's result. Recommendation
   [mine]: build the Before-E039 set first, since E039 is cheaper and decides whether dreaming is needed.

## Appendix A: pseudocode

```
# E040b weights
def token_weights(tokens, history_ngrams, n=3, floor=0.2):
    w = []
    for i, t in enumerate(tokens):
        f = max(history_ngrams.get(tuple(tokens[max(0,i-n+1):i+1]), 0), 0)
        w.append(max(floor, 1.0 / (1.0 + f)))
    return w

# E040b bucket weights (entropic, adaptive beta)
def bucket_weights(errors, kl_budget=ln(2)):
    find beta by bisection so that KL(softmax(beta*errors) || uniform) == kl_budget
    return N * softmax(beta * errors)       # mean weight 1.0

# E040c reward
def reward(student_expr, gold_expr):
    return 1 - levenshtein(student_expr, gold_expr) / max(len(student_expr), len(gold_expr))
```

## Appendix B: considered and rejected

| Idea | Source | Why rejected |
|---|---|---|
| Weight-space edit of a copy direction | 08, 09 | E038c: diffuse. Gemma 270M case in 08 is ours. |
| Self-modifying weight matrix | 11 | Only the delta-rule memory is useful; self-modification has no place in a shipped 4.4M model. |
| Hope architecture | 12 | Too large a change for one experiment. |
| LLM-generated self-edits (SEAL) | 01 | The evaluator already gives exact data; no LLM needed. |
| RL for the strategy generator | 02, 04 | Compute cost; the archive plus PUCT gives the useful part. |
| Flow-matching or hypernetwork weight generation | v2 sources | Needs a model zoo we do not have. |

## Sources

- SEAL: https://arxiv.org/abs/2506.10943
- Search over Self-Edit Strategies: https://arxiv.org/abs/2601.14532
- Test-time MASS: https://arxiv.org/abs/2603.03524
- TTT-Discover: https://arxiv.org/abs/2601.16175
- SIA, harness and weights: https://arxiv.org/abs/2605.27276
- Agentic Test-Time Training (aTTT): https://arxiv.org/abs/2607.03441
- QueST: https://arxiv.org/abs/2605.13369
- Sparks of Weight-Space Programming (uploaded blog, 08)
- WeightLoop: https://arxiv.org/abs/2611.07319
- Weight-space programming, image restoration: https://arxiv.org/abs/2611.04268
- Self-Referential Weight Matrix: https://arxiv.org/abs/2202.05780
- Nested Learning / Hope: https://arxiv.org/abs/2512.24695
- Language Models Need Sleep: https://arxiv.org/abs/2606.03979
- Survey on Recursive Self-Improvement: https://arxiv.org/abs/2607.07663
- Earlier sources: see `STAGE3_RESEARCH_PLAN.md` Sources.
