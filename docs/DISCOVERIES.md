# ECLIPSE discoveries: what we learned about the models, training and platform

> **2026-11-14 update:** See [PROJECT_DISCOVERIES.md](../PROJECT_DISCOVERIES.md) for the newer synthesis, E048's resolution of injection tokenization, completed host integer-reference results, and an implementation audit of X01–X48. In particular, X45's reported correlation is a hard-coded constant; X40 and X42 do not measure the quantities claimed in their conclusions. Do not use those headlines as established findings. This older digest below is preserved as historical context.

Written 2026-11-12 from a full read of the repository at commit `650fc8c` (docs, `agent_state/`, experiment
folders, training/reference/compiler code and tests). Purpose: one place a new agent can read to avoid
re-learning things the project already paid for.

How to use this file:

- It is a digest with pointers. The evidence stays in the cited file. If this file and the cited file disagree,
  the cited file wins and this file should be fixed.
- Labels are the project's: `[host]` laptop float/QAT, `[host-int]` Python integer reference,
  `[CEmu-standin-rom]` headless CEmu on the stand-in ROM (OS 5.3, not a Python edition), `[device]` physical
  calculator, `[ESTIMATE]` not measured. **There are no `[device]` results anywhere in this repository.**
- Items marked **NEW** were found during this read by checking code directly. They are not recorded in
  `FACTS.md` or `DECISIONS.md` yet.
- Section 9 covers work on sibling branches that is **not merged** into this branch.
- Add a discovery here when it would change what a future agent does. Give the number, the label and the file.

---

## 1. Read these first (the ten that matter most)

1. **Distillation plus QAT from a trained teacher is the only quantization recipe that worked.** Post-training
   quantization is unusable at this size (5.19 nats vs 1.53), and QAT from random init is clearly worse (1.95)
   (E017 `[host]`).
2. **Plain beats clever, repeatedly.** Hadamard rotation, mirror-descent quantization, lookup-table kernels,
   shift-requantization helpers, per-layer embeddings, a shared anchor expert and weight-space edits all lost
   to the simple baseline (E016, E018, E023, E035, E034, E032, E039).
3. **The Stage 3 student's arithmetic failures are digit copying, not grammar and not loops.** It writes valid
   `<calc>` syntax 98.7% of the time but only 59.3% of expressions are right; about two thirds of the errors
   are pure copy errors on operands (E036, E038 `[host]`).
4. **The injected-result tokenization is unresolved, and R1's premise looks wrong (NEW, section 4.6).** Training
   data has the `▁` token (929) before the result digits. R1 strips it at runtime. With it stripped the student
   repeats `</calc>` in 7/133 replies; with it kept, 0/133.
5. **Checkpoint selection must use the metric you care about.** Selecting on the general-chat loss during the
   arithmetic pivot saved the untrained iteration-0 student (E036 run1).
6. **Every speed estimate so far has been too optimistic.** stories260K: predicted 1 to 10 s per token, measured
   15.72 s. Stage 2: about 128 to 137 s per token. The Stage 3 estimate is 107,040 ticks per token, which is
   3.27 s `[ESTIMATE]`, already over the 1 s gate G6.
7. **The eZ80 compiler never emits `MLT`.** An 8-bit multiply in C is a 416-cycle library call. Hand assembly
   with `MLT` is 3.5x to 5.6x faster and is the kernel everything else is compared against (E002, E006, E010).
8. **Archive space is 42 sectors of 64 KB, not a byte budget.** Each AppVar must sit inside one sector and
   send order matters. A set that fits by bytes can still be refused (E025, E026).
9. **The integer reference for Stage 3 is not finished and its building blocks disagree with the QAT model in
   several places (section 5).** Do not assume `[host]` numbers carry over to `[host-int]`.
10. **State files drift.** `STATE.md`, `STAGE3_PROGRESS.md`, experiment IDs and the plans contradict each other
    in a few places (section 8). Check git and the experiment folder before trusting a summary.

---

## 2. Quantization and training recipe

### 2.1 What won

| Finding | Numbers | Source |
| --- | --- | --- |
| Distill + QAT from teacher init beats QAT from random, which beats PTQ | 1.5304 vs 1.9499 vs 5.1943 nats, ternary g128, 4,000 iterations | E017 `[host]` |
| Loss is `0.5 * KL(teacher ‖ student) + 0.5 * CE` in both Stage 2 and Stage 3 | same recipe reused | `train/train_stage2_ternary_student.py`, `train/distill_stage3_student.py` |
| Straight-through estimator beats MD-tanh mirror descent | 1.5304 vs 1.6439 nats; hard-rounding the MD model cost 0.056 nats at the end | E018 `[host]` |
| No rotation beats Hadamard rotation | 1.5304 vs 1.5535 nats; sign agreement with teacher 0.979 vs 0.788 | E016 `[host]` |
| Q8.8 group scales cost almost nothing | +0.0037 nats (1.530352 to 1.534048) | FACTS, P4-T07 |
| Re-quantizing ternary matrices to INT8 per-row scales costs nothing | 1.530351 vs 1.530352 nats | E024/E027 `[host]` |
| A bigger teacher was needed for Stage 3 | 4.2M teacher (Stage 2, 1.322 nats on TinyStories) replaced by 23.08M (2.4922 nats on SimpleStories after only 300 iterations) | E022, E029 `[host]` |

Caveats that matter when citing these: every arm is one seed and one small budget (4,000 iterations, about 33M
tokens). E018's MD-tanh is an approximation of the paper (AdamW, fixed scales, faster beta growth). E016 did not
rotate `w2` (input 640 is not a power of two). None of these results says the losing idea fails at larger scale.

### 2.2 Details that bit us

- **Teacher-initialized students keep the teacher's signs** (0.98 sign agreement). That is far above the
  commercial model in E019 (0.75) only because training was short, so the two numbers are not comparable.
- **Hadamard rotation moves codes away from the teacher's sign pattern** (zero fraction 0.08 vs 0.29), so the
  rotated student starts from a different function and 4,000 low-LR iterations do not recover it (E016).
- **Embedding row scales must round UP (ceil), not to nearest.** Nearest let the largest weight of a row become
  code 128 and clip (DECISIONS, P5-T01.1). Note the Stage 3 exporter uses round-to-nearest for the scale and
  then clips codes to ±127, so the same clipping can occur there (`compiler/export_stage3_integer_parameters.py`).
- **Per-row INT8 scales of real layers are about 3.6e-4 to 6.2e-4.** Q8.8 rounds them to zero. Use Q24 (DECISIONS,
  pass 21).
- **KV cache steps need int32 Q16, not int16 Q8.8**, because small vectors are not representable (P5-T01.2.1).
- **Compare the integer model against the DEQUANTIZED student, not the latent float weights.** The latent
  weights are not what the student computes with (P5-T01.2.1).
- **MNIST specifics:** 16x16 input with a 64-wide MLP tops out near 97.5% in float; QAT gave 98.01% and the
  integer reference 97.96%. One symmetric scale per layer (not per row) is what the reference implements. INT4
  lost 1.52 points to INT8, ternary g128 reached 95.82%, binary is 3.48 points below ternary. The logic-gate
  network reached 95.35% at 8,000 gates x 4 layers, and each doubling of gates cost about 4x training time for
  about 1 point (E007, DECISIONS).
- **`sample_training_batch` must return contiguous arrays** or the eval path crashes on this torch build.
- **Five greedy samples from BOS are one sample.** Greedy decoding is deterministic (E022).

### 2.3 Stage 3 QAT specifics (`train/stage3_model.py`)

- Linear layers are `PowerOfTwoInt8Linear`: INT8 codes with **one power-of-two shift per tensor** (not per
  row), `shift = ceil(log2(127 / max|w|))` clamped to 0..14, codes clamped to ±127.
- **Shifts float for the first half of training and are frozen halfway.** `distill_stage3_student.py` un-freezes
  the warm-start checkpoint's shifts at the start, so a distill run can change shifts that an earlier run froze.
- The student is INT8, **not ternary**. Ternary is the Stage 2 student and the E035 kernel fixture only. Several
  planning documents still say "ternary" or "2-bit" for Stage 3.
- The router is hard top-1 in the forward pass with a straight-through softmax gradient.
- Only some activations are fake-quantized: minGRU gate (0..255), candidate and state (÷127), attention q/k/v
  (×64), expert hidden (×64, clamped 0..255). **The residual stream and every linear output are unquantized
  float in QAT.** The integer reference has to invent their format (section 5).
- The shipped config has no norm inside the layers (only `final_norm`), one attention layer with a single head
  and no positional encoding, and `max_seq_len` 128.

---

## 3. Stage 3 architecture findings

Final config: `train/configs/stage3_final.json`. 6 layers `[mingru, mingru, mingru, attn, mingru, mingru]`, width
256, 4 routed ReLU-squared experts of 256 hidden, hard top-32 mask, class-factored 32x32 head, copy operator,
4,405,760 parameters. This is the plan's **fallback size** (6 layers, 4 experts), not the 8-layer, 6-expert,
8M proposal in `docs/STAGE3_CONTEXT.md` section 5.

| Finding | Numbers | Source |
| --- | --- | --- |
| Recurrent layers matter far more than attention for this data | bot-token loss: pure attention 2.1365, hybrid 1.6961, pure recurrent 1.6861 | E031 `[host]` |
| Hybrid was chosen by a tie-break, not by quality | within 0.59% of pure recurrent, fewer estimated ticks (107,040 vs 112,129 `[ESTIMATE]`) | E031 |
| Attention did not help name recall | all three arms 11/12 at a 128-token context | E031 |
| The copy operator is the only add-on that helped | 1.6961 to 1.5920 (-6.14%), `<end>` rate 0.889 to 0.978, 4-gram repetition 0.111 to 0.022 | E032 `[host]` |
| The top-32 mask helps quality, it is not just a speed trick | unmasked control 1.8073 vs 1.5920 | E032 |
| Top-32 is baked in: larger k at inference is much worse | selection accuracy 76/133 at k=32, 53 at 48, 26 at 64, 4 at 128 | E038d `[host]` |
| The class-factored head did not cost quality | dense-head control 1.6432 vs 1.5920, and 21,810 more estimated ticks | E032 |
| Per-layer embeddings, shared anchor, attention-last: rejected | -0.78%, +8.33%, -0.01% | E032 |

Read these with care: every E031/E032 arm is **250 iterations, batch 16, one seed** on a chat set of about 191
conversations. The differences between hybrid and pure recurrent are inside what one seed can produce.

How the copy operator actually works: `logits += sigmoid(copy_gate(h)) * 1.5 * context_presence`, where
`context_presence` is 1 for every vocabulary token that has appeared so far. It raises **any token present in
the context**, not "the next digit in sequence". The gate sits at 0.95 to 0.99 on both right and wrong digit
positions, so it does not discriminate (E038e). Its scale 1.5 is already the best value (section 9).

---

## 4. Stage 3 data, evaluation and the arithmetic pivot

### 4.1 Data facts

- **Chat data is tiny.** Codex generation hit the plan's usage limit after 263 deduplicated conversations
  (211 train, 52 eval), against a plan of 400 gold plus 50,000 bulk. After the 45-token reply cap: 191 train and
  45 eval (26 general, 12 recall, 7 `<calc>`). Later additions: 70 owner-supplied, then 167 more (51
  Claude-written under an owner override), giving 428.
- **The arithmetic pivot replaced the mix.** 2,569 generated arithmetic and unit-conversion rows were added and
  the active file became 2,657 rows, **all of which contain `<calc>`**. General-chat ability was expected to
  drop and did (section 4.3). The active file is `datasets/stage3_chat/train/chat_train_45tok.jsonl` (gitignored).
- **A fixed 5% of training rows (133, seed 20261112) is the selection split.** It is removed from training by
  `split_selection_rows_out_of_training`. The 150-row arithmetic eval is opened once per final candidate only.
- **Near-duplicate filtering at 0.92 rejects number variants of one template.** The arithmetic generator uses
  exact dedupe instead.
- **Every `<calc>` answer in generated data comes from `reference/stage3_calc_evaluator.py`**, so data cannot
  teach a wrong result. The C evaluator matches it on 311/311 vectors `[CEmu-standin-rom]`.
- Codex structured output: the schema root must be an object (an array root returns HTTP 400), and every
  declared property must be in `required` (use nullable fields).
- `tok_v1`: 1,024 pieces, 7 special tokens at IDs 3..9 including an added `</calc>`. Identity normalization, so
  decode(encode(text)) is exact. Ten unknown-token turns exist in the original 191 rows.
- SimpleStories and TinyStories losses are not comparable (story validation is about 4.1 nats for the Stage 3
  student, 1.53 for the Stage 2 student on TinyStories).

### 4.2 Loss masking

- Loss counts only bot-turn tokens, and **injected `<calc>` result digits have zero loss** in both teacher
  fine-tuning and distillation (`encode_conversation_with_bot_and_calc_mask`, `masked_kl_divergence`).
- Consequence: the position after `</calc>` is never trained. In "no injection" eval mode the teacher repeats
  `</calc>` in 113/133 replies. That is an artifact of the eval mode, not a reasoning loop (E038a).
- Arithmetic metrics are measured on the expression the model writes (`generate_bot_reply_raw_without_calc_injection`),
  not on text after the injected result.

### 4.3 Results of the arithmetic pivot (E036 `[host]`)

| Metric (150-row eval) | Teacher (S3-T18b) | Student (S3-T19b) |
| --- | --- | --- |
| Valid `<calc>` syntax | 99.3% | 98.7% |
| Expression answer accuracy | 98.0% | 59.3% (target 80%, falsified) |
| Arithmetic bot-token loss | 0.12 | 0.21 |
| Old 45-token general eval loss | 5.59 (was 1.24) | 3.78 (was 1.59 at warm start) |

- **Distillation did not transfer exact digits.** The teacher is nearly perfect and the student is not, in 1,500
  iterations.
- Student accuracy by category: unit conversion 40/40, word problems 9/10, arithmetic 24/45, calc errors 8/15,
  reverse conversion 7/25, precedence 1/15. Accuracy falls with how many digits must be copied, not with how
  many training rows the category has (precedence has 204 rows).
- Failure classes among the 61 wrong rows: 41 copy error only, 12 copy plus wrong operator or shape, 6 wrong
  operator or direction with correct numbers, 2 syntax (`docs/STAGE3_RESEARCH_PLAN.md`). Fixing copying alone
  would give at most 130/150.
- The student does not learn to produce overflowing expressions for `ERR` cases.
- **Selection lesson:** run1 selected on the general 45-token loss, which never improved, so the saved "best"
  was iteration 0. Run v2 selects on expression accuracy over the 133 rows, then loss.

### 4.4 Why weight edits were closed (E038, E039 `[host]`)

- The digit-error direction is unreliable: only 61 wrong digit positions (below the 100 floor), split-half
  cosine 0.286 to 0.452 (needs 0.7), top two layers hold 41.1% of the norm (needs 50%).
- Projecting out the measured loop direction changed nothing: 8 clamp-free configs all had paired b=0, c=0. The
  4 width-32 configs clamped a code and were rejected. Changed codes were 0.04% to 0.33% of 4,405,760.
- The student is ReLU-squared with top-1 routing, so the "double negative" SwiGLU regime from the Goodfire paper
  cannot occur in it. Unit regimes here are K (kept), M (active but masked), C (closed).
- The real signal is the copy check: layer-3 attention lands on the matching prompt digit at 31.1% of wrong
  digit positions versus 71.9% of right ones (40.7-point gap).

### 4.5 Rules for accepting a change (use these, they exist for a reason)

- One row of 150 is 0.67 points and the standard error at 59% is about 4 points. Compare paired against the
  incumbent: b = wrong to right, c = right to wrong. Keep only if b - c >= 5 and a one-sided sign test gives
  p < 0.1.
- No-regression limits against v2: 45-token eval loss <= 3.858, story loss <= 4.239, syntax >= 98%.
- Only numbers in the shipped decode mode count. E038a is the example: 0 loops as shipped, 5.3% when one token
  changes.
- Every intervention needs a size-matched random control. Any targeted data round keeps at least 70% replay.
- A weight "reading" is not evidence. Only forward passes with controls are.

### 4.6 NEW: the `▁` (929) before injected results is in the training data

Checked on 2026-11-12 with `tok_v1` and `encode_conversation_with_bot_and_calc_mask`:

```text
bot text "<calc>81+81</calc>162."  as encoded for training:
  ▁ <calc> 8 1 + 8 1 </calc> ▁ 1 6 2 ▁ . ▁ <end>
whole-string encoding of the same text:
  ▁ <calc> 8 1 + 8 1 </calc> 1 6 2 .
```

The training encoder calls SentencePiece once per segment, and SentencePiece puts `▁` (ID 929) at the start of
every segment. So training rows have 929 after `</calc>`, before `.`, before `<end>` and before `<user>`/`<bot>`.

- R1's hypothesis says "training places result digits directly after `</calc>`". The encoder output above
  contradicts that. R1 is merged, so `encode_calc_result_tokens` now strips 929 and
  `tests/test_stage3_runtime_injection.py` asserts the stripped form.
- This matches the measurements: E038a found 0/133 student loops with 929 kept and 7/133 with it stripped, and
  the post-R1 census is 7/133.
- `docs/STAGE3_RESEARCH_PLAN.md` (R1') independently recommends keeping 929. It was written after R1 merged and
  the code was not changed.
- Before the runtime is ported to C, decide this once: either revert R1, or retrain with whole-string encoding.
  The same question applies to the other segment-boundary `▁` tokens, each of which also costs one generated
  token of the 45-token budget.

---

## 5. Stage 3 integer reference: known gaps between QAT and integer semantics

S3-T20.1 (parameter export) is done; S3-T20.2 (full integer forward) is in progress. The primitives in
`reference/stage3_integer_ops.py` were written before the final model and differ from `train/stage3_model.py`:

| Operation | QAT model (`[host]`) | Integer primitive (`[host-int]`) |
| --- | --- | --- |
| Expert activation | `relu(h)^2`, then top-32, then ×64 and clamp 0..255 | **NEW: no ReLU.** `relu_squared_expert` squares negative accumulators (input `[10,0]`, up rows `[-8,0]` and `[8,0]` returns `[100,100]`). The two parity tests only use non-negative values, so they pass |
| Top-32 order | selected on the float activation **before** saturation | selected **after** clamping to 0..255, so saturated units tie |
| Top-32 ties | `torch.topk`, tie order unspecified | lowest index wins |
| minGRU candidate | `tanh` | no tanh table exists anywhere outside `train/` (tables are ReLU-squared, sigmoid, exp only) |
| Attention score scale | `q·k / sqrt(64)` on values quantized at ×64 | `q·k / 128`, clamped to int8 |
| Residual stream | unquantized float | undefined so far |
| Copy operator | float `sigmoid(gate) * 1.5` added to logits | `copy_or_generate` is a stub that returns its inputs |
| Rounding | ties to even for weights (PyTorch `round`) | ties away from zero for shifts and divisions |

Other points:

- The "20-prompt parity test" cited for E039 runs a synthetic identity expert on hashed 0/8 vectors. It is not
  parity on the real checkpoint.
- `compiler/export_stage3_integer_parameters.py` defaults to `build/S3-T17/winner_checkpoint.pt`, not the
  distilled `S3-T19b` student. Pass `--checkpoint` explicitly.
- The export is 73 parameter records and 4,408,345 bytes. The archive is 42 x 65,536 = 2,752,512 bytes. By
  arithmetic alone (nothing was packed or sent), **the full INT8 parameter set does not fit the archive.** The
  expert matrices are about 3.15M of those bytes (6 layers x 4 experts x 2 x 65,536). S3-T21 has to resolve
  this before S3-T22 can load anything.
- Earlier lesson from stories260K that still applies: a one-LSB change in one weight left all logits unchanged,
  so a negative control must corrupt a whole tensor.

---

## 6. Calculator kernels, speed and memory

All `[CEmu-standin-rom]`. Treat speedups as relative; the stand-in ROM is not the target hardware.

### 6.1 Costs

| Fact | Value | Source |
| --- | --- | --- |
| Compiled-C per-operation cost over loop baseline | add8 90, add24 96, call 249, add32 374, mul8 416 cycles | E002 |
| MNIST MLP per inference | plain C 14.16M cycles (295 ms), zero-point C 13.16M, MLT assembly 2.96M (62 ms) | E006 |
| MLT speedup grows with row length | 3.53x at 16x10 to 5.64x at 256x64; MLT fastest on all 14 shapes | E010 |
| Zero-point trick alone | only 0.3% to 2.6% faster than plain C | E010 |
| Archive read penalty | +5 cycles per 8-bit read, +15 per 24-bit read; +0.85% on a full layer | E003, E004 |
| RAM vs VRAM | identical in CEmu | E003 |
| Cost model (plain-C INT8 only) | 618.6 cycles per MAC + 3,042 per output; 1.11% error on five held-out nets | E009 |
| stories260K | 15.72 s per token | E020 |
| Stage 2 ternary / mixed | 136.75 / 127.6 s per token | E021, E027 |
| Where Stage 2 time goes | tied output head 52.5%, ternary kernel 32.0%, requantization 6.7%, INT8 dot 2.2% | E028 |
| 256x256 kernel bake-off (ticks) | MLT 5,816; active-skip 15,809; bit-plane 29,261; 4-trit 101,747; 5-trit 183,738 | E035 |
| Generic signed-shift helper | 1.63x slower than the multiply/shift it replaced | E034 |

### 6.2 What these mean

- **The output head, not requantization, was the Stage 2 bottleneck.** The prediction that requantization was
  at least half was falsified (6.69%). This is why Stage 3 uses a class-factored head.
- **Lookup-table kernels lost every time, but never in a fair fight.** E023 (5.13x slower) and E035 (best arm
  2.72x slower) compare compiled C against hand assembly. They justify shipping MLT INT8 now. They do not show
  that an assembly lookup kernel would lose.
- **A per-layer kernel "compiler" cannot beat a fixed kernel on cycles** because MLT wins on every shape. G4 was
  only met after redefining the objective to cycles under an archive budget (D001), and the per-token totals
  there are sums of isolated layer calls `[ESTIMATE]`. The mixed program's measured gain was 6.7%, not the
  predicted 11 to 21%.
- **Isolated layer timings do not add up to network time.** Ladder totals differ from E006 network totals by
  +7% (plain) and -11% (MLT), cause not identified. A cycle win counts only inside a whole-token timing.
- The Stage 3 estimator (`estimate_stage3_architecture_ticks_32k_per_token`) scales one measured number
  (0.0887 ticks per MAC) and assumes a 64-token attention window, not 128. It has never been checked against a
  full-model run.
- 5-trits-per-byte packing saves 20% of bytes (786,444 vs 983,040) but needs division by 3 to decode, and was
  the slowest kernel in E035.
- OpenEvolve with a local 7B model found nothing in 30 iterations; it could not produce assembling eZ80 code.

#**S3-K1 on the OS 5.8.2 ROM [CEmu-ti84ce-os5.8.2].** For the archive-streamed INT8 kernel, applying
the signed rounding correction before shifting, patching the shift entry point, folding the zero-point bias
into the accumulator initializer and reusing the activation patches reduced 10,330 ticks to 10,148 across
four bit-exact steps. In the last step, patching once per width within the timed pass saved 91 ticks.
A register row counter and shared unsigned activation sums then reached 10,015 ticks. Reading two weights per bank-local POP.SIS BC reduced the median to 9,778 ticks. Chunks spanning banks use the long stack stream. With a 31-pass control at 9,777 ticks, assembly activation patching reached 9,736. Precomputing 24-bit row corrections at a cost of 1,600 additional RAM bytes reached 9,706 ticks. Patching the rounding operand reached 9,689. See `experiments/S3_k1_dense_kernel/followup_results.csv`.

**Five minGRU projection pairs [CEmu-ti84ce-os5.8.2].** Sharing one activation patch per gate/candidate
pair saved 258 ticks per pass. Alternating their 128-row chunks cost 39 ticks, so the winner kept
each projection contiguous. With the real T17 shifts (all 9) and an assembly activation patch loop,
655,360 MACs took 17,564 median ticks versus 18,047 for the adapted K1 seed. All 2,560 outputs
matched the signed integer oracle. See `experiments/S3_mingru_bench/results.csv`.

## 6.3 Memory

- Static data per program (BSS plus heap) is about 61 KB. A 64 KB static array fails to link.
- stories260K therefore runs at 64 KV positions (40,960 bytes), and Stage 2 puts its KV cache in VRAM at
  `0xD40000` (borrowed; the screen is not drawn during the run).
- Tables are read in place from archive rather than copied to RAM.
- AppVar payload limit is 65,512 bytes. LibLoad and its 10 libraries cost about 2.9 KB of RAM and 37 KB of archive.
- Archive: 42 usable 64 KB sectors, next-fit in send order. Check any set with `tools/archive_sector_model.py`
  before sending. Sector reuse after deletion and device behaviour are not measured.

---

## 7. Toolchain, emulator and workflow traps

### 7.1 eZ80 and CE toolchain

- `timer_Get()` hangs on a `TIMER_CPU` timer. Use `timer_GetSafe(2, TIMER_UP)`.
- The 48 MHz timer is 24 bits and wraps every 0.35 s. Anything longer must use `TIMER_32K` (1 tick = 30.5 µs).
  **Tick counts are not cycle counts.** Kernels were kept under about 16.7M cycles for the same reason.
- `unsigned int` is 24 bits. A uint32 hash stored in it is silently truncated. Use `uint32_t`.
- clang-ez80 19.1 crashes on asm `"+r"` constraints for 8/24-bit values and on an 8-bit accumulator next to a
  32-bit index. Use 24-bit accumulators.
- `index * 3` on 24-bit elements is a multiply library call in strided walks. Use byte offsets.
- C symbols get a leading underscore in assembly. The MLT kernel passes arguments through static globals and
  never relies on the upper byte of a 24-bit `MLT` result (its definition on device is unknown).
- **The CEdev `build` target only depends on `bin/<NAME>.8xp`.** Deleting object files does not rebuild. A
  negative-control binary was byte-identical to the real one until `bin/<NAME>.*` was removed first.
- Device builds (`make ECLIPSE_DEVICE=1`) need LibLoad plus all 10 libraries archived, or the program shows
  "Need LibLoad" / "Library Missing". Cycle counts match emulator builds (32 of 32 kernels).
- Without LibLoad, archived AppVars are found with `os_ChkFindSym`; the payload is `12 + strlen(name)` bytes
  after the returned pointer on the stand-in ROM. Device convention is unverified. Programs guard it with a
  magic check.
- The toolchain has no call that starts another program, so the launcher is a menu. Keypad codes are not
  contiguous. Measurement names are at most 15 characters.
- Unsigned Apps cannot be installed on the stand-in ROM, and arTIfiCE does not cover OS 5.3.

### 7.2 Emulator harness

- The runner is `tools/run_calculator_program_in_cemu.py` around a patched `cemu-headless` (one `dump-ram`
  command). It reads the result block out of RAM. There is no total cycle counter in the headless protocol.
- The launch key sequence is specific to the stand-in ROM's program list.
- CEmu is deterministic: identical reruns prove reproducibility, not hardware behaviour.
- eZ80-ai (E037) stayed on a blank screen in this harness, so there is no baseline number for it.

### 7.3 Host and repository workflow

- Run scripts as modules from the repository root (`python -m train.x`). Direct script invocation fails imports.
- `third_party/llama2.c` has its own `train.py` and `model.py`. Scripts juggle `sys.path` to import its `model`
  without shadowing the repo's `train` package. A local `datasets/` folder also shadows the Hugging Face
  `datasets` package for `find_spec`.
- `nohup ... &` children do not survive an agent tool call. Use a detached process (`start_new_session=True`).
- **Worktrees have no `.venv`, `build/`, `datasets/`, `third_party/` or `CEdev/`** (all gitignored).
  `make -C tests fast` fails there. Use the main checkout's `.venv` and read assets from it. Do not symlink
  `build/`: tests write into it.
- `train/distill_stage3_student.py` defaults write to `experiments/E033_student_distillation` and
  `build/S3-T19`. Pass `--experiment-dir` and `--output-checkpoint` for any new run or it overwrites E033.
- `train/generate_arithmetic_chat.py`, `pivot_arithmetic_chat.py` and `style_mix_arithmetic_chat.py` take the
  repository path as `argv[1]` and import SentencePiece from `~/spm_pkg`.
- Checkpoints live under gitignored `build/`: teacher `S3-T08` (pretrained), `S3-T18` (chat), `S3-T18b`
  (arithmetic); student `S3-T17` (warm start), `S3-T19` (E033), `S3-T19b` (arithmetic, current incumbent,
  sha256 `2d441a07…`).
- Commits carry no Co-Authored-By or "Generated with" lines (owner preference, DECISIONS 2026-11-12).

---

## 8. Inconsistencies to be aware of

| Topic | What conflicts | What to trust |
| --- | --- | --- |
| Experiment IDs | "E036" is both the arithmetic pivot and the runbook's gate G6 timing experiment. "E039", "E040", "E041" mean weight edits in `docs/E038_edit_plan.md` and constrained decoding / error-gated loss / slot tokens in `docs/STAGE3_RESEARCH_PLAN.md`. "E045" names two different experiments on two branches | the experiment folder name |
| H013 gold review | `STATE.md` says queued; `HUMAN_QUEUE.md` and commit `650fc8c` say done, with 26 fixes listed but not applied | HUMAN_QUEUE |
| Student size | context doc says 8 layers, 6 experts, about 8M, ternary; shipped config is 6 layers, 4 experts, 4.4M, INT8 | `train/configs/stage3_final.json` |
| E033 baseline loss | quoted as 1.3797, 1.38, 1.4661 and 1.47 in different files (the eval-era training set changed between them) | re-measure before comparing |
| Teacher old-eval loss after the pivot | 5.59 in E036 results, 5.48 in the edit plan | E036 `results.md` |
| "Stage 2 is slow because of requantization" | stated in the context doc; falsified by E028 | E028 |
| Result injection | R1 (merged) strips 929; training data and R1' say keep it | section 4.6 |
| `calc_syntax_valid_rate: 0.0` in `stage3_final.json` and E033 | measured before the arithmetic pivot on 7 rows; not the current state | E036 |
| Manual vs practice | matmul shift is `>> 16` (not `>> 32`), stories260K uses 64 positions, timing uses `timer_GetSafe` | `DECISIONS.md` |

---

## 9. Unmerged work on sibling branches (not on this branch, verify before relying on it)

Seen on 2026-11-12. All `[host]` on the 133-row selection split unless noted, single seed.

| Finding | Numbers | Where |
| --- | --- | --- |
| **Constrained `<calc>` decoding works** (digits inside `<calc>` must prefix a number the user typed or a known constant; runtime only, no training) | 76/133 to 111/133; drift guard passed; verdict KEEP, now the shipped decode mode on that branch | `stage3-orchestrate-agent-swarm`: `experiments/E039_drift_guard/verdict.md` |
| Oracle ceiling for fixing copying only | 117/133; 16 failures remain (10 operator/direction) | same branch, `oracle_ceiling.md` |
| A length-balanced probe split is much harder | baseline 9/200, constrained 42/200; 0 correct at 4 to 6 digits for the baseline | same branch, `experiments/monitor_probe_E039/root_cause.md` |
| Copy-operator scale 1.5 is already optimal under constrained decoding | 0.5: 98, 1.0: 106, 1.5: 111, 2.0: 109, 3.0: 106 of 133 | `s3-e045-run`: `experiments/E045_copy_scalar_sweep` |
| A trained pointer-style digit copy head helps in raw mode | 84/133 vs 76 baseline (b/c 13/5, p=0.048); a uniform-boost control got 74; wrong digit positions 61 to 38. Float softmax, no integer kernel yet | `task/E045-pointer-copy`: `experiments/E045_pointer_copy` |
| Training rows vs post-R1 runtime injection | 2,599 of 2,657 rows differ | swarm branch `STATE.md` (F96), consistent with section 4.6 |
| Integer forward close to QAT after fixing op order | T17: 1.6006 vs 1.5920 nats (+0.54%); T19b: 3.768 vs 3.782. The fix: top-32 before saturation, keep residual range, subtract the attention maximum before limiting LUT deltas | untracked `build/S3-T20/*.json` in the main checkout; hypothesis on `task/S3-T20.2-integer-reference` |
| Scorer hygiene bug | trailing whitespace may be rejected and `str.isdigit()` accepts non-ASCII numerals; no saved result affected | swarm branch |
| The 150-row eval was read once for the E039 drift guard | treat it as consumed for E039 | swarm branch `DECISIONS_AGENT.md` |

---

## 10. Open questions worth an experiment

1. Result-injection tokenization (section 4.6). Cheap to settle and it blocks the C runtime.
2. Does the 4.4M INT8 student fit 42 sectors, and at what token rate in a whole-model CEmu run? Nothing about
   Stage 3 speed is measured.
3. Operator and direction errors (`*` vs `/` in reverse conversion, precedence) remain after copying is fixed.
4. Long operands: the probe split shows near-zero accuracy at 4 to 6 digits.
5. General chat regressed from 1.38 to 3.78 nats after the pivot. Nothing has tried to recover it.
6. Whether a hand-assembly lookup kernel beats MLT is still unknown.
7. Everything on the device: timings, the archive sector rule, the AppVar pointer offset, `MLT` upper byte,
   shadow-register safety under interrupts.

2026-11-18 [host-int] Think Harder scope calibration: locked v4 fact_question gold requires factual answers (chat + answer_required + reply_regex_any), so refusing all 20 cannot raise its 0/20 answer score. Track refusal coverage separately for the owner-requested refusal policy. See experiments/S3_think_harder_openevolve/refusal_checks/README.md.

2026-12-02 Next-model backlog for Calc II / advanced `<calc>` CAS (`S3-T19` frozen limits):
- **Retrain `<calc>` prompt-to-CAS translation on Calc II forms:** `S3-T19` was trained on `datasets/stage3_tool_train/train_v1.jsonl` (arithmetic, `solve`/`csolve`, `conv`, basic `int <poly>`, `diff sin/cos`) and drops parentheses/tokens on Calc II prompts (e.g. `integrate 1/(x^7+1)` -> `int 1/x^7+1)`). Add reverse product rule, algebraic/partial-fraction tricks, trig/rationalizing substitutions, and non-elementary integrals to tool training data.
- **Expand `calc_allowed_tokens` (`calc/infer_stage3_chat/src/main.c`):** Currently 55 of 1,024 tokens inside `<calc>...</calc>`; add letter/function tokens needed for `e`, `ln`, `sqrt`, `tan`, etc. while keeping `stage3_model_step_subset` fast.
- **Multi-line / larger CAS output buffer (`text_res[40]`, `CHAT_LINE_MAX_LEN=56`):** Long closed forms like `int sqrt(tan(x))` (~75 chars) and `int (x^2-1)/(x^4+1)` (~41+ chars) exceed the 39-char `text_res` cap.
- **Definite numerical integration (`int <expr>,a,b`):** Add integer/fixed-point Simpson or Gauss-Legendre fallback in `stage3_calc_eval.c` when bounds `a,b` are given on non-polynomial or non-elementary integrands (`e^(-x^2)`, `sin(x)/x`, `sqrt(1+x^3)`).
