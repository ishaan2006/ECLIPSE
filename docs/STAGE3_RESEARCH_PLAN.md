# Stage 3 research plan: tricks from the November 2026 papers, merged with E038

Status: plan only. Written 2026-11-12 after E038 finished (merged 11:53 local).
Supersedes the experiment order in `E038_edit_plan.md` section 4 after E038. Its rules (section 5) still hold.
Every number below is `[host]` unless marked. Paper numbers are as reported by their authors.

## 0. Short version

E038 closed the weight-edit route and pointed at copying:

- Digit-error direction: split-half cosine at most 0.452, top-2 layers 41.1%. Diffuse, so no edit.
- k sweep: k=32 is best (76/133); k=48 drops to 53/133.
- Copy check: layer-3 attention lands on the matching prompt digit at 31.1% of wrong positions versus
  71.9% of right ones. The copy gate is about 0.95 to 0.99 everywhere, so it does not discriminate.
- Loops appear only in the counterfactual strip929 mode (student 7/133). Shipped mode: 0/133.

A new breakdown of the 61 E036 student failures (150-row eval, read only from the saved E036 records):

| Failure class | Rows | Example (model vs gold) |
|---|---:|---|
| A. Copy error only, same expression shape | 41 | `351+90` vs `351+905`; `666+34` vs `66+34` |
| B. Copy error plus wrong operator or shape | 12 | `366*67` vs `366-771` |
| D. Numbers legal, wrong operator or direction | 6 | `427*7` vs `427/7`; `-142+403` vs `-142*403` |
| Syntax or no calc | 2 | `(89*4` vs `(8*45)-19` |

Two thirds of all errors are pure digit-copy errors. Fixing copying alone puts the eval at up to 130/150
(86.7%), above the 80% target that E036 missed.

The plan, in order of value per hour:

1. **E039 Constrained `<calc>` decoding** (runtime only, no training). Numbers inside `<calc>` may only be
   numbers the user typed or known constants. Targets class A directly.
2. **E040 Error-gated distillation loss** (one loss term). Extra weight on tokens the student gets wrong.
3. **E041 Slot tokens** (conditional). The model writes `<n1>*<n2>`, and the runtime fills in the digits.
   Fewer tokens per reply, and copying is no longer the model's job.
4. **E042 Verified dreaming curriculum.** Failure-driven, programmatically checked data rounds with
   replay. Targets classes B and D.
5. **E043 Trunk-branch mixture search and soup.** Cheap data-mix tuning from the v2 checkpoint.
6. **E044 Dust integer-exact polish** (exploratory, gated). Zeroth-order training through the exact shipped
   integer forward.
7. **Agent-loop upgrades A1 to A3:** a dream pass over `agent_state/`, AIDE2 harness rules, and a kernel
   proxy check.

Dropped: the old E039 loop-direction weight edit (see section 3, R1').

## 1. What each paper contributes

| Paper | Take | Skip |
|---|---|---|
| A Circuit for In-Context Learning (Gao and Gao, arXiv 2611.05344) | (1) Copying is retrieval: keys at slots, readers match. If the needed feature is not linearly readable at the query, no number of demos makes it bind. Writing the key in by hand raised accuracy from 50% to 71%. This motivates D1 and the runtime fixes. (2) A hand-set 3-layer circuit reproduced the behaviour exactly. (3) A from-scratch 3.4M model grew single-head readers (no populations needed at that size). The gate formed only when the training data penalised retrieval. (4) Every claim used size-matched random controls. | Population and brake analysis at 3B+ |
| Towards Interpreting Any Residual Stream Direction (MAEM, arXiv 2611.08465) | (1) Positional and formatted-digit features are the hardest class to elicit: 40.4% failure for formatted-digit features and 40.9% for induction/repeated-text features, versus an 11.6% base rate. This matches our copy problem. (2) Training only on failures fixed 26 features and broke 304. Replay halved the damage. This makes replay mandatory in E042. (3) Outputs are verifiable by a forward pass. | Training a 27B metamodel |
| Weight-space programming audit (Ahmed, arXiv 2611.08070) | Weight "reading" by an LLM is local arithmetic plus dataset priors. It does not trace the computation. Any future weight edit must be validated by forward passes with controls, never by a reading. | Reading small CNNs |
| A Night at the LLM Zoo (Biggs et al., arXiv 2611.07103) | Trunk-then-branch training: branches from one trunk differ only in data mix and stay aligned (cosine 0.80 to 0.89 within a mixture). A quadratic fit over the mixture was the best closed-form predictor. Replicate branches give the seed-noise floor. Used in E043. | Flow-matching weight generation (needs a 100-model zoo) |
| Internalizer (Devine et al., arXiv 2610.11715) | Error-gated loss L + λ·L_err on tokens whose argmax is wrong. Aimed at "names and numbers". The gated term alone was unstable, so keep the plain loss as an anchor. λ ranged from 0.2 to 1.5. Used in E040. Reverse distillation (warm up on small models, port to a big one) supports testing ideas on proxies first. | The hypernetwork itself |
| MemDream (Lu et al., arXiv 2609.34545) | (1) Probe before failures happen. Rule-based probes exposed failures at 0.36 versus 0.15 for LLM probes. (2) Ground every probe answer in source, never in generated text. (3) Soft decay instead of deletion: removing it cost 14.1 F1. (4) Stop after 2 to 3 rounds; over-consolidation set in by round 8. (5) Top-30% probe filtering beat top-50%. Used in E042 and A1. | GRPO-trained agents |
| Recursive self-improvement, AIDE2 (Weco, arXiv 2609.26457) | Public signal for search, private held-out grade for acceptance. About a quarter of rejected rewrites looked better on the public signal. Bandit over strategy arms plus forking the best every 5 steps on a plateau. Bounded context. Failure memory at a bug rate of at least 15%. Root-cause before fix. Compress log spam. Isolated kernel speedups often did not survive in real models (reward hacking fell from 55% to 32% along the lineage). Used in A2 and A3. | The full RSI loop |
| Dust (Q Labs, Oct 2026) | Zeroth-order training by perturbing activations per token. Needs no differentiability, so it can train through a hard top-32 mask, top-1 routing, integer rounding and the calc runtime. 2M model at 10M tokens: Dust 5.171 (16k draws) versus backprop 5.180. Used in E044. | Pretraining at scale |
| LaLa-World (Song et al., arXiv 2610.27851) | (1) Data from fixed templates narrows the language: paraphrasing cost 6.8 points without broader data. Add phrasing variety to the arithmetic generator. (2) Score candidate actions with a cheap model before acting. This is the spirit of E039: check the expression before the runtime evaluates it. | World models, robotics |
| Training Natural Schemers (Mitrani Hadida et al., arXiv 2610.26551) | Two policies that agree on the training/monitored distribution can diverge outside it, and the reward cannot tell them apart. Our version: only shipped-mode numbers count. E038a is the example: 0 loops when shipped, 5.3% when one token changes. | The scheming organism |
| Earlier: Anthropic "The components of agent memory" (6 Nov 2026), Google "Language Models Need Sleep" (arXiv 2606.03979) | Offline dreaming over agent notes (A1). A curriculum from the model's own generations, with each dream scored by whether a short fine-tune on it helps (E042). | Upward Knowledge Seeding (the model cannot grow) |

## 2. Plan

```
E038 done (diffuse direction, copy misses)
   |
E039 constrained <calc> decoding ---------- pass? -> becomes shipped decode mode
   |                                                 (all later numbers measured with it)
D1 probe: is "next prompt number / digit index" linearly readable at <calc> positions?
   |
E040 error-gated loss (one term) ---------- keep if b-c >= 5, p < 0.1
   |
E041 slot tokens --------- only if copy errors remain >= 5 rows after E039, or the token saving matters
   |
E042 verified dreaming rounds (2-3 max) ---- target classes B and D
   |
E043 trunk-branch mixture + soup
   |
E044 Dust polish ------------------------- only if host vs host-int gap >= 3 rows
```

Every experiment changes one thing, commits `hypothesis.md` first, selects on the 133 rows only, and reads the
150-row eval once per final candidate.

### E039: constrained `<calc>` decoding (runtime only)

Source: the copy-by-reference idea from RAG, the ICL circuit result (the student's readers miss the digit),
LaLa's "check before acting", and Weight Oracles (via 2611.08070) delegating parameter-free work to code.

Rule, applied only between `<calc>` and `</calc>`:

```
S = numbers in the user turn  U  constants C
C = {1000, 60, 100, 12, 3, 7, 16, 24, 36, 5280, 3600, 168, 365, 10, 2}
    (every number seen in a training <calc> but absent from its prompt, at least 5 times; 2,657 train rows)
b = digits of the number currently being written

digit d allowed      if some s in S starts with b+d
operator, ')', '</calc>' allowed only if b is empty or b is in S
everything else      unchanged grammar
no token allowed     -> fall back to unconstrained, log it
```

Worked examples (from the E036 failures):

```
"what is 351 plus 905"   S = {351, 905} U C
  model: 3 5 1 + 9 0 </calc>      "90" not in S, so </calc> is blocked
  allowed after "90": 5 only      -> 351+905   correct

"i have 66 apples and get 34 more"   S = {66, 34} U C
  model: 6 6 6 ...                "666" prefixes nothing in S, so 6 is blocked
  allowed after "66": operators   -> best allowed is '+', then 34   correct
```

Cost on the calculator: greedy decoding needs the joint score c[class(t)] + t[t] only for the allowed
tokens. That is at most about 15 rows instead of 64, so constrained steps are cheaper than normal ones.

Steps:
1. Python reference in `reference/` plus unit tests: the two examples above, negative numbers, brackets,
   constants as prefixes of prompt numbers (3 and 351), and the fallback path.
2. Measure on the 133 selection rows in shipped mode (current injection with 929): accuracy, paired b/c,
   fallback count.
3. If kept, add it to the integer reference with golden vectors, then the C runtime (`[host-int]`, then
   CEmu).

Gate: b - c >= 5 and one-sided sign test p < 0.1 against v2 in the same mode. Prediction: most of class A
recovers. Selection goes from 76/133 to about 100 to 110/133.

Honesty for the demo: describe it as "the runtime only accepts numbers the user typed or standard unit
factors". It is a tool grammar, like the `<calc>` evaluator itself.

### D1: linear probe for copy features (diagnostic, minutes)

Source: the ICL circuit paper's encoder bound. A class that was not linearly readable at the arrow never
bound, however many demos the prompt held.

At each expression-digit position, fit logistic probes per layer for (a) which prompt number is being
copied and (b) which digit index within it. Use a held-out split, with a shuffled-label control.
- If not readable before layer 3: data rounds (E042) will not fix copying. That supports E039 and E041.
- If readable but attention still misses: the reader is the bottleneck. That again points to E039 or E041,
  not more data.

### E040: error-gated distillation loss

Source: Internalizer.

```
L = 0.5 KL + 0.5 CE                                   (current distill_stage3_student.py)
L' = L + λ · CE[bot tokens where student argmax != target]
```

- λ in {0.5, 1.0}, from the v2 checkpoint.
- 300 iterations at 0.25x the E036 learning rate, shifts frozen, selection every 50 iterations on the 133
  rows.
- The calc result mask stays as is.
- Measure in the shipped decode mode (E039 on if it was kept).

Prediction: a small gain (3 to 8 rows) that partly overlaps E039.

### E041: slot tokens (conditional)

Run only if, after E039, copy errors still cost at least 5 selection rows, or the token saving is wanted for
speed.

- Target `<calc><n1>*<n2></calc>`. The runtime substitutes the user's numbers in order of appearance, and
  also substitutes slots in the reply text.
- `3413*8815` is about 9 digit and operator tokens; `<n1>*<n2>` is 3. That saves about 2 seconds per reply
  at 2 to 3 tokens per second.
- Vocabulary stays 32x32: replace the 4 least-used BPE pieces (check tokenizer stats).
- Deterministic rewrite of the existing rows, no Codex.
- Fine-tune the teacher on slot data first, then distill. Otherwise the KL targets disagree.
- Precondition: D1 (a) shows the slot index is readable, or the model can at least count numbers.

### E042: verified dreaming curriculum

Sources: Google Sleep (dreams scored by whether they help), MemDream (probe, diagnose, repair, soft decay,
stop early), MAEM J.4 (failure-only training breaks more than it fixes), LaLa (phrasing variety).

One round:

```
1 dream     5,000 fresh prompts from generate_arithmetic_chat.py with wider digit lengths (1-6),
            all operators, and new phrasing arms (paraphrase lists, not Codex)
2 probe     run the student in shipped mode; label failures A/B/D/syntax;
            bucket by category x operator x digit length x phrasing arm
3 data      30% rows from failing buckets, 70% replay of the current mix;
            buckets at 100% are down-weighted (x0.2), never dropped
4 score     optional: 50-iteration fine-tune of a copy per candidate batch; keep the top 30% of batches
            by selection-loss change
5 train     300-iteration distill from the incumbent
6 accept    paired sign test on the 133 rows plus the no-regression limits; otherwise keep the incumbent
stop        after 2-3 accepted rounds, or when no bucket improves
```

Every answer comes from `reference/stage3_calc_evaluator.py`, so no dream can teach a wrong result.

Expected targets:
- Reverse-conversion direction (`*` versus `/`): reverse conversion is 7/25 with 419 rows, versus 910 rows
  for forward conversion.
- `%` and minus confusions.
- Precedence: 1/15. Partly syntax, partly copy.

### E043: trunk-branch mixture search and soup

Source: LLM Zoo.

- Trunk: the v2 student (or the E042 incumbent).
- Branch 5 short distills (about 225 iterations, 15% of the E036 run) at different mixes of arithmetic,
  unit conversion, reverse conversion, STE/normal share and general chat rows.
- One replicate branch at the same mix gives the seed-noise floor.
- Fit a quadratic over the mix weights to the selection score. Try the predicted best mix.
- Try a uniform soup of the top 2 branches: average dequantized weights, requantize at the frozen shift,
  reject on any clamp.
- R1' (below) can be folded into the trunk-branch data here, since it only changes context tokens.

### E044: Dust integer-exact polish (exploratory)

Precondition: measure the gap between the QAT forward (`[host]`) and the integer reference (`[host-int]`) on
the 133 rows. Skip E044 if the gap is under 3 rows.

Method:
- Run the Python integer forward exactly as shipped: top-32 mask, top-1 routing, E039 constraint, calc
  injection.
- Add Gaussian noise to each linear layer's output at every token. Reward each token's noise by its own
  loss change. Keys and values also get credit from later tokens (γ near 1, as in the paper).
- Update float shadow weights from the reward-weighted noise times the layer input, then requantize at the
  frozen shift.
- Population 1k to 4k draws, a few hundred updates.

This trains the model it ships, with no STE mismatch. Cost on MPS is unmeasured; estimate it with one update
first.

### R1': align training to the runtime, not the runtime to training

- E038a: stripping 929 at runtime makes the student loop (7/133) and the teacher loop (29/133).
- Current injection gives 0/133 for both.
- So keep the shipped injection with 929. At the next retrain (E041 or E043), encode injected results in
  the training data exactly as the runtime injects them. The result digits already have zero loss, so only
  the following context changes.
- This replaces the old R1 and the loop-direction edit.

### Parked

- Weight-space edits: closed by E038c, and the 2611.08070 audit says edits must be proven by forward
  passes with size-matched random controls.
- Hand-set copy head (ICL paper section 12 shows hand-set circuits work): E039 is the runtime version of
  the same idea, without cycle cost.

## 3. Agent-loop upgrades

### A1. Dream pass over `agent_state/`

Sources: Anthropic dreaming, MemDream.

Current always-read notes: DECISIONS 38 KB, FACTS 24 KB, LOG 48 KB. After each merged experiment, run a
separate session that may write only STATE.md, FACTS.md and a dream log.

1. **Probe.** Ask a fixed, rule-based list of questions the next session must answer. Examples:
   - Current best checkpoint and its selection score?
   - Shipped decode mode?
   - Open gates?
   - Active training file and row count?
   - Last three verdicts?
   - Open human-queue items?

   Answer each from FACTS/STATE, then check it verbatim against `experiments/*/results.md`, git log and
   LOG.md.
2. **Diagnose** with MemDream's grid:
   - buried: the fact is present but hidden in long text. Repair: extract it.
   - scattered: the fact is split across files. Repair: write a summary with pointers.
   - redundant: the fact is stated twice. Repair: merge.
   - noisy: the fact is stale. Repair: demote it to an Archive section.
3. **Never delete.** Demote instead. This matches the no-delete setup.
4. **Stop** after 2 to 3 rounds.
5. Keep STATE.md as an index of at most 200 lines with pointers.
6. DECISIONS.md written by the human is read-only.

### A2. Harness rules (AIDE2)

- Root-cause diagnosis is required before any fix.
- If at least 15% of recent runs crash, put the top 3 recurring error signatures into the next prompt.
- Read a bounded summary: STATE plus the last 3 experiments, never all of LOG.md. Tail and deduplicate
  `run.log` before reading it.
- Plateau rule: after 5 experiments without an accepted gain, fork the incumbent under a different strategy
  arm (decoding, data, objective, architecture). Pick the arm by UCB over past wins.
- Public/private split as now: the agent searches on the 133 rows, and the 150-row eval is read once per
  final candidate.

### A3. Kernel proxy check

A cycle win counts only if it survives inside a full-model CEmu token timing. An isolated kernel benchmark
or `compiler/estimate_kernel_cycles.py` alone is not enough.

## 4. Rules (carried over, plus three new ones)

Carried over from `E038_edit_plan.md` section 5:
- Paired b/c against the incumbent, keep only if b - c >= 5 and p < 0.1.
- No-regression limits: 45-token eval loss <= 3.858, story loss <= 4.239, syntax >= 98%.
- Select on 133 rows only.
- One change per experiment.
- Labels `[host]` / `[host-int]`.
- Never commit weights.

New:
1. **Shipped mode only.** Accuracy counts only in the shipped decode mode: current injection, E039 once
   kept, integer runtime once available.
2. **Controls.** Every intervention gets a size-matched random control (random direction, random rows,
   random heads).
3. **Replay.** Any targeted data round keeps at least 70% replay.

## 5. Predictions

- E039 is the big step: selection about 100 to 110/133. The eval upper bound from class A alone is 130/150.
- D1 shows the copy index is weakly or not linearly readable before layer 3.
- E040 gives a small gain, partly redundant with E039.
- E042 fixes most reverse-conversion direction errors within 2 rounds and leaves precedence syntax
  as the residual.
- E044 is skipped, because the QAT and integer gap is small.

## Sources

Local papers in `~/Downloads/ai_papers_2months`:
- 2611.05344 (ICL circuit)
- 2611.08465 (MAEM)
- 2611.08070 (weight-space programming audit)
- 2611.07103 (LLM Zoo)
- 2610.11715 (Internalizer)
- 2609.34545 (MemDream)
- 2609.26457 (AIDE2)
- 2610.27851 (LaLa-World)
- 2610.26551 (natural schemers)
- qlabs_dust.html (Dust)

Web: Anthropic, "The components of agent memory" (6 Nov 2026, via https://xenospectrum.com/en/anthropic-agent-memory-dreaming-analysis/);
"Language Models Need Sleep", arXiv 2606.03979 (https://www.emergentmind.com/papers/2606.03979).

Repo evidence: `experiments/E038_error_localization/results.md`,
`experiments/E036_arithmetic_pivot/student/arithmetic_eval_records.jsonl`,
`datasets/stage3_chat/train/chat_train_45tok.jsonl`.
