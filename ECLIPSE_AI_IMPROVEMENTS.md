# ECLIPSE AI & Calculator Runtime: Future Improvements Roadmap

This document covers all proposed improvements for the **ECLIPSE** language model, `<calc>` tool-use library, decode-time self-correction, eZ80 hardware/SRAM optimizations, and TI-84 Plus CE OS integration.

> **Note on Numbers:** Existing repository measurements are labeled with their verification domain (`[host]`, `[host-int]`, `[CEmu-standin-rom]`). All projected speedups, memory savings, and accuracy gains for unbuilt features below are **unmeasured engineering estimates**.


> **Research expansion, 2026-11-14:** Sections 5–24 add 160 candidate improvements and an experiment menu; sections 25–27 add a comprehensive checklist of 116 experiment specifications. Full retraining is allowed, including architecture and tokenizer replacement. These are proposals, not demonstrated calculator improvements. The additions exclude the views, graphs, capture systems, causal-analysis workbenches, and diagnostic experiments already proposed in `claude/FFN_OBSERVATORY_VIEW_IDEAS.md` and `claude/FFN_OBSERVATORY_GRAPH_CATALOG.md`. Sections 1–4 are preserved as earlier proposals; section 5 corrects assumptions that should not guide implementation.

---

## 1. Expanded `<calc>` Tool Library & Symbolic Math Engine

### 1.1 Rich Function & Equation Library Inside `<calc>`
- **Current State:** `reference/stage3_chat_runtime.py` and `reference/stage3_calc_evaluator.py` evaluate basic integer arithmetic (`+`, `-`, `*`, `/`, `%`, parentheses) inside `<calc>...</calc>` spans and inject the computed result back into the token stream.
- **Improvement:** Expand the `<calc>` evaluator to dispatch named mathematical, scientific, and geometric functions while keeping neural network weight size unchanged:
  - **Calculus:** `integ(poly, a, b)`, `deriv(poly, x)`
  - **Algebra & Number Theory:** `quad_roots(a, b, c)`, `gcd(a, b)`, `lcm(a, b)`, `solve_lin(a, b, c)`
  - **Geometry & Physics:** `hypot(a, b)`, `circle_area(r)`, `kinetic_energy(m, v)`
  - **Trigonometry:** `sin_deg(x)`, `cos_deg(x)`, `tan_deg(x)`
- **Implementation Notes:**
  - Extend `reference/stage3_calc_constraint.py` (`CalcExpressionConstraint`) so function identifiers and commas are permitted tokens inside `<calc>...</calc>`.
  - Keep function names short (`int`, `diff`, `gcd`, `sqrt`) so they fit within the 1,024-token SentencePiece vocabulary (`datasets/stage3_tok_v1/tok_v1.model`) and the 45-token reply cap.
  - On the target calculator, bind directly to TI OS ROM math routines (such as `fnInt` and native trig routines) where applicable to consume ~0 KB of user RAM (estimate).

### 1.2 Tiny Polynomial Calculus Evaluator (< 4 KB C Code Estimate)
- **Motivation:** Prompts such as `"integral of f(x) through 1 and 15 when f'(x)= 3x^2+2x-1"` fail when treated as basic arithmetic (`[host]` observation run `nic_run` emitted `<calc>(1-12)*1</calc> -> -11`).
- **Improvement:** Add a deterministic table-driven polynomial parser and power-rule evaluator ($\int_a^b c x^n dx = \left[\frac{c}{n+1}x^{n+1}\right]_a^b$ and $\frac{d}{dx} c x^n = n c x^{n-1}$) inside the `<calc>` runtime.
- **Impact:** Exact rational/integer evaluation of polynomial derivatives and definite integrals with negligible RAM footprint (estimate: < 4 KB code size).

### 1.3 Multi-Step `<calc>` Scratchpad Chaining
- **Motivation:** Multi-step word problems (e.g., distance = rate $\times$ time across two legs) benefit from intermediate values rather than a single nested expression.
- **Improvement:** Train and prompt the model to emit sequential `<calc>` spans in a single reply (`First leg: <calc>60*2</calc> 120. Second leg: <calc>45*3</calc> 135. Total: <calc>120+135</calc> 255.`), optionally binding temporary variables (`a=120`, `b=135`) across spans within the same turn.

---

## 2. Decode-Time Self-Correction & Verification (Zero Extra Neural Weights)

### 2.1 Unit-Directionality Sanity Checker in `<calc>`
- **Observed Failure Mode (`[host]`):** On `"how many feet are in 96 inches"`, the model recalled the conversion constant `12` but multiplied instead of dividing (`<calc>96*12</calc> -> 1152 feet`).
- **Improvement:** Add a compact (~1 KB estimate) unit hierarchy table (`mm < cm < in < ft < yd < m < km`, `ml < l`, `sec < min < hr`) to the `<calc>` post-processor.
- **Mechanism:** When the prompt converts from a smaller unit (`inches`) to a larger unit (`feet`), the numeric magnitude must decrease. If the model emits `* 12`, the verifier flips the operator to `/ 12` before injecting (`96/12 -> 8 feet`).

### 2.2 Operator-Confidence Branching (Best-of-2 Micro-Rollout)
- **Motivation:** Arithmetic errors inside `<calc>` frequently come down to a narrow logit margin between two operators (`+` vs `*`, or `*` vs `/`).
- **Improvement:** When the top-1 vs top-2 operator logit margin inside `<calc>` falls below a calibrated threshold, evaluate both candidate expressions and run a 2-token lookahead after result injection. Select the branch with higher sequence log-probability.

### 2.3 Algebraic Back-Substitution Verification
- **Mechanism:** When the user asks to solve an equation (e.g., `2x + 5 = 17`) and the model proposes `x = 6`, the runtime substitutes `6` into the left-hand side (`2*(6) + 5 == 17`) to verify equality before emitting the final tokens, resampling or repairing if the check fails.

---

## 3. Hardware & eZ80 Low-Level Inference Optimizations

### 3.1 Reclaim 76.8 KB of Extra SRAM via 8-Bit Palettized VRAM Mode
- **Hardware Fact:** The TI-84 Plus CE has 153,600 bytes ($320 \times 240 \times 2$) of dedicated VRAM starting at `0xD40000`, while user RAM is limited to ~154 KB (`agent_state/FACTS.md`).
- **Improvement:** Switch the LCD controller (`lcd_Control`) to **8-bit palettized color mode** ($320 \times 240 \times 1 = 76,800$ bytes). The upper half of VRAM (`0xD52C00`–`0xD657FF`, **76.8 KB**) becomes contiguous, fast scratch SRAM.
- **Estimated Impact:** Increases usable working RAM by ~50% (estimate), providing space for recurrent state caches, larger buffers, or unpacked lookup tables.

### 3.2 Swappable MoE "Expert Cartridges" in Archive Flash
- **Hardware Fact:** Archive Flash has 42 usable 64 KB sectors (~2.71 MB free, `agent_state/FACTS.md`), while each `SequenceRoutedExpertMLP` layer routes tokens across 4 experts (`train/stage3_model.py`).
- **Improvement:** Keep the shared model backbone (embeddings, minGRU layers, attention layer) resident in RAM, and store domain-specialized MoE expert weight AppVars in Archive Flash:
  - *Cartridge A:* Arithmetic & Unit Conversions
  - *Cartridge B:* Algebra & Calculus
  - *Cartridge C:* Physics, Chemistry & Constants
  - *Cartridge D:* General Q&A & SimpleStories
- **Estimated Impact:** Multiplies effective domain knowledge without exceeding the ~154 KB user RAM limit.

### 3.3 Collapse Boilerplate Openings into Single "Macro-Tokens"
- **Motivation:** Most math replies begin with 5–6 tokens of polite framing (`"Here you go. <calc>"`, `"Good question. <calc>"`, `"Sure. <calc>"`). At ~2–3 tokens/s (target estimate), 5–6 tokens cost ~2 seconds before calculation begins.
- **Improvement:** Add single macro-token IDs (or a deterministic prefix fast-forward in the runtime decoder) for standard opening phrases before `<calc>`, shaving an estimated ~1.5–2.0 seconds off time-to-first-answer.

### 3.4 Confidence-Based Early Exit (Layer Skipping)
- **Mechanism:** On highly predictable tokens (such as closing `</calc>`, `.`, or `<end>`), when Layer 3 or Layer 4 exceeds a calibrated integer logit-margin threshold, skip Layer 5's MoE FFN computation and project directly to the class-factored output head.
- **Estimated Impact:** ~15–25% reduction in average cycles per generated token on predictable suffix tokens (estimate).

### 3.5 Persistent minGRU Hidden State + Attention Window Ring Buffer
- **Architecture Fact:** Layers 0, 1, 2, 4, and 5 are `SequenceMinGRULayer` recurrent layers, and Layer 3 is a windowed `SequenceCausalAttentionLayer` (`train/configs/stage3_final.json`).
- **Improvement:** Persist the 256-dim int8 minGRU state vectors and Layer 3's sliding KV window across generation steps and multi-turn conversations so each new token requires an $O(1)$ single-step forward pass rather than re-encoding the full prefix.

### 3.6 Active-Row Sparse Expert Execution (`stable_top32` Exploitation)
- **Architecture Fact:** Each routed expert applies `relu_squared_div_64` followed by `stable_top32`, guaranteeing at most 32 of the 256 intermediate neurons are non-zero entering `down_proj`.
- **Improvement:** Ensure the eZ80 kernel loops strictly over the $\le 32$ non-zero active indices during `down_proj` accumulation ($8\times$ fewer column accumulations than dense $256 \times 256$), and optionally use per-token-class active masks in `up_proj`.

---

## 4. Calculator OS & Ecosystem Integration

### 4.1 Interactive Screen Graphing (`<plot>...</plot>`)
- **Concept:** Allow the model to emit `<plot>Y1=(X-2)^2-3; Xmin=-5, Xmax=10, Ymin=-10, Ymax=10</plot>` in response to graphing requests.
- **Mechanism:** The runtime writes the tokenized expression into the TI OS `Y1` equation variable, configures window bounds, and triggers the OS graph redraw routine.

### 4.2 Calculator Variable & Memory Interop (`<store>` and `<fetch>`)
- **Concept:** Read and write native TI-84 real variables (`A`–`Z`, `Ans`) from chat replies (e.g., `<store>T=12.75</store>`), allowing users to immediately use chatbot outputs in standard calculator calculations.

### 4.3 Live Statistical List Assistant (`L1`–`L6`)
- **Concept:** Support tags like `<stat>linreg(L1, L2)</stat>` or `<stat>mean(L1)</stat>` that read the user's active OS list variables (`L1`–`L6`), compute summary statistics or regression lines, and explain the findings in plain English.

### 4.4 Flash-RAG (Archive Flash Formula & Constant Lookup)
- **Concept:** Store a compressed lookup AppVar of physics constants, geometry formulas, and chemistry data in the 2.71 MB Archive Flash. When the model emits `<lookup>gravity_force</lookup>`, the runtime injects the exact formula and constant into the context window.

### 4.5 New Style Conditioning Tags: `<tutor>` and `<formula>`
- **Concept:** Alongside `<normal>` and `<ste>`, train two additional style prefix tokens:
  - `<tutor>`: Explains intermediate algebraic steps before showing the final number.
  - `<formula>`: Emits only the bare equation and numeric result with zero conversational filler.

### 4.6 TI-BASIC Program Generator (`<basic>...</basic>`)
- **Concept:** Translate natural-language requests (e.g., *"write a program that counts 1 to 10"*) into tokenized TI-BASIC bytes written directly to a `prgm` variable in RAM.

### 4.7 Soft-Key Predictive Typing on the Top 5 Graphing Keys
- **Concept:** Map the 5 top hardware keys (`Y=`, `WINDOW`, `ZOOM`, `TRACE`, `GRAPH`) to the top-5 predicted next words or math templates (`convert`, `what is`, `evaluate`, `solve`) using prefix dictionary matching + model logits to speed up `ALPHA` keypad entry.

---

## 5. Basis for the expanded catalog

### 5.1 Scope and what is actually known

This is a broad design space, not a shortlist or a claim to exhaust every possible invention. Ideas that need a new model, tokenizer, data mixture, runtime, or product tradeoff are included. Training can happen on the Mac; the deployed system must work offline on the TI-84 Plus CE Python's eZ80, without a host doing inference. None of the new proposals is claimed to have been implemented or measured in this research pass.

The checked configuration is [stage3_final.json](train/configs/stage3_final.json): width 256, six layers, five minGRU layers and one attention layer, four experts per layer, top-32 FFNs, vocabulary 1,024, and a class-factored head. The newer [project discoveries](PROJECT_DISCOVERIES.md) supersede stale conclusions in the older digest: the full integer reference exists, result-injection tokenization was resolved in E048, and packed INT4 already has host-integer evidence. Those accomplishments are baselines, not new ideas below.

Relevant local constraints and evidence:

- Target CPU is 48 MHz with 8×8 `MLT`, no FPU, and native 24-bit `int`. Available RAM is approximately 147,563 bytes in the measured setup; archive allocation is approximately 42 sectors of 65,536 bytes. Actual free capacity depends on installed content. Sources: [Stage 3 context](docs/STAGE3_CONTEXT.md), [archive findings](experiments/E026_archive_sector_rule/conclusions.md).
- The full INT8 export is 4,408,345 bytes, larger than that archive budget. The current configuration is not automatically a deployable memory layout. Model bytes, scales, tokenizer, code, tables, and sector waste all count.
- E048 reports 107/133 arithmetic-selection successes for its INT8 deployed-decode reference and 108/133 for packed INT4, with different per-row outcomes. This is `[host-int]`, not device speed or generalization evidence. [E048](experiments/E048_deployed_decode_mode/conclusions.md).
- Historical hand-written MLT kernels beat the tested C lookup implementations. Reopening lookup kernels needs a materially different implementation and a fair assembly baseline, not a repeated claim that ternary must be faster. [E035](experiments/E035_kernel_bakeoff/results.md).
- Full Stage 2 timings were far slower than optimistic forecasts. Neither a small parameter file nor a low MAC count establishes interactivity. Report prompt ingestion, time to useful answer, and full reply time as well as tokens/s.

### 5.2 Corrections to earlier proposals

Sections 1–4 are retained, but these qualifications take precedence:

1. Calling OS math routines is not zero-RAM arithmetic. Account for their ABI, temporary objects, precision, stack, and preservation of model buffers. Exact integer/rational results and OS approximate results need different contracts.
2. Unit conversions cannot be repaired reliably by flipping an operator based only on answer magnitude. Celsius/Fahrenheit, negative values, squared units, rates, and reciprocal quantities break that heuristic. Use typed quantities and explicit conversion semantics (I061–I063).
3. Expert cartridges trade archive storage and switching cost; they do not multiply physical capacity. A full shared backbone need not fit in RAM. Stream weights from archive and stage only measured hot blocks.
4. Palettized graphics does not make a second framebuffer universally free. `graphx` supports drawing into and swapping buffers. Scratch use must be exclusive of that buffer, account for library state, and restore the display on exit. [Official graphx documentation](https://ce-programming.github.io/toolchain/libraries/graphx.html).
5. Persisting recurrent state changes semantics if the trained runtime resets or replays a truncated context. Define eviction/reset behavior and train against it. Layer skipping must still maintain every recurrent state needed by later tokens.
6. The tokenizer is SentencePiece in the checked runtime; do not infer a byte-BPE implementation from the earlier planning text. Retokenization requires new embeddings, data encoding, export, and golden vectors.
7. The compiler/MLT observation is local evidence about the tested compiler and kernel, not a timeless claim about every compiler version.

### 5.3 Reading the ideas

Every ID below is a distinct candidate intervention, not an observatory feature. **A** means an adaptation of established methods or ordinary engineering; **S** means a speculative ECLIPSE design worth falsifying, not a claim of worldwide novelty. **R0** needs no model training, **R1** needs calibration or fine-tuning, and **R2** needs retraining or a changed architecture/tokenizer. Entries give a mechanism, calculator cost or obstacle, and a first experiment. Sources R01–R25 are linked in section 23. General engineering proposals are not attributed to papers that did not study them.

## 6. Weight storage and quantization (I001–I010)

- **I001 — Mixed precision within Stage 3 matrices [A/R1].** Allocate INT8 only to sensitive rows or groups and INT4/INT2 elsewhere, extending the existing whole-matrix storage approach. Include per-group flags and scales in the sector budget. Test equal-size exports against the existing uniform INT4 candidate, including operator and operand accuracy. Related: R01, R02.
- **I002 — Train ternary weights from the beginning [A/R2].** Train a tiny ternary student with integer-compatible scales instead of applying PTQ to an INT8 checkpoint. Compare equal archive bytes and measured execution time, not equal parameter count. Keep embeddings/head wider if needed. BitNet is motivation, not evidence it works at four million parameters: R03.
- **I003 — Four-level asymmetric quantization [S/R2].** Compare `{-2,-1,0,1}` against symmetric ternary and signed INT4. Learn offsets or compensate row sums explicitly; the extra negative level could help skewed matrices but adds correction work. Train matched students and time the actual unpack/add kernel.
- **I004 — Sparse high-precision exceptions [A/R1].** Store most weights in INT2/INT4 plus a small indexed list of INT8 corrections. This spends bytes only on hard-to-quantize entries. Benchmark correction-list traversal; random flash accesses may outweigh saved multiplications. Compare equal total bytes, including indices. Related: R01, R02.
- **I005 — Learned scalar codebooks [A/R1].** Replace uniform INT4 values with 16 learned integer values per tensor or block. A nibble indexes a tiny RAM table before MLT. Measure whether reconstruction quality beats uniform INT4 enough to justify table loads and codebook bytes. Related: R02.
- **I006 — Product-quantized weight blocks [A/R2].** Encode short weight subvectors with reusable centroids, precomputing input–centroid dot products per token. Bound the table size before training. Compare eight- or sixteen-centroid blocks against direct INT4 MLT; centroid evaluation can dominate small matrices. Related: R04.
- **I007 — Power-of-two weight alphabets [A/R2].** Train weights in a small shift/add alphabet, such as zero and signed powers of two. Shift instructions and decoding replace MLT only where actually faster. Include packed-code overhead and compare against ternary and INT4 at equal quality; multiplication removal alone is not a win.
- **I008 — Low-bit base plus low-rank repair [A/R1].** Approximate a sensitive matrix as a low-bit base plus two small integer matrices. Merge the repair if possible; otherwise budget the two additional products. Sweep repair rank 2/4/8/16 with QAT. This differs from storing isolated exception weights.
- **I009 — Block-local lossless weight compression [A/R0].** Compress independent archive blocks and decode one reusable tile into RAM. Include offset tables and worst-case decode time. Reject full-model decompression and streams that require scanning preceding experts; compare bytes saved against repeated tile-load latency. Related: R02.
- **I010 — Scale metadata compression [A/R1].** Share or delta-code quantization exponents across neighboring groups, expanding them at load time. Group-size selection includes scale bytes and quality, not just raw weight bits. Test group sizes 16/32/64/128 and tensor scales with identical full-model evaluation.

## 7. Smaller architectures and reusable computation (I011–I020)

- **I011 — Deep-and-narrow student [A/R2].** Explore widths 96/128/160/192 with more layers instead of width 256. Dense products shrink quadratically but sequential depth adds overhead. Select by measured per-answer latency and quality. MobileLLM motivates the search; its published sizes do not prove this much smaller regime: R05.
- **I012 — Shallow-and-wide control [A/R2].** Also test two to four wider layers, with equal archive and execution budgets. On eZ80, fewer nonlinearities and layer transitions may beat the deep-and-narrow choice. This is an explicit counter-hypothesis, not a presumption that depth always wins.
- **I013 — Cross-layer weight tying [A/R2].** Reuse one or two recurrent/FFN blocks at several depths, with tiny layer-specific scale/bias vectors. Flash savings can fund a better tokenizer or tool library. Execution still repeats; measure quality at fixed total depth and storage. Related: R05, R06.
- **I014 — Grouped channel mixing [A/R2].** Replace selected dense products with independent groups plus occasional channel shuffles or narrow mixing layers. This makes contiguous small kernels possible. Test whether groups lose cross-feature reasoning; count shuffle copies and all mixer work. Related: R07.
- **I015 — Low-rank recurrent projections [A/R2].** Factor gate/candidate matrices into a shared narrow projection and separate outputs. Sweep rank and account for the extra intermediate buffer. Test long-turn recall as well as immediate arithmetic; a cheap bottleneck may destroy state capacity.
- **I016 — Convolutional token mixer [A/R2].** Replace some recurrent layers with short causal depthwise convolutions and pointwise projections. State is a bounded ring buffer; taps and dilation determine reachable context. Compare copy and dependency-length accuracy against minGRU at equal eZ80 time.
- **I017 — Diagonal leaky state [S/R2].** Give channels fixed or learned power-of-two decay constants with a small shared mixing projection. Updates use shifts and adds. Test whether multiple time scales retain names and task state; this is a simplified recurrent alternative, not a drop-in minGRU equivalence.
- **I018 — Learned hard gates [A/R2].** Train minGRU-like gates to select hold, replace, or a small discrete blend, avoiding general sigmoid/blend arithmetic. Penalize excessively frequent updates only during training. Test both state drift and update frequency; sharp gates can make learning unstable. Related: R08, R09.
- **I019 — Split memory and language channels [S/R2].** Reserve a small high-precision recurrent lane for operand identity and dialogue state; use a larger low-bit lane for language. Cross-lane projections are explicit and small. Compare against uniform precision at identical RAM and flash budgets.
- **I020 — Tiny encoder plus action decoder [A/R2].** Encode the prompt once, then emit compact actions rather than a full sentence token stream. A deterministic renderer handles results and explanations. This can run with far fewer autoregressive steps, but narrows open-ended generation. Test complete task success and seconds per answer.

## 8. Experts, routing, and capacity allocation (I021–I030)

These are deployable training/runtime changes, not the catalogs' oracle-route enumeration or routing visualizations.

- **I021 — Shared expert basis with small expert deltas [A/R2].** Store a common projection and low-rank or sparse expert-specific changes. Compute the shared portion once. Unlike the earlier always-on anchor expert, this factorizes the weight matrices themselves. Test total bytes, routed accuracy, and whether delta work erases savings.
- **I022 — Expert-specific diagonal modulation [A/R2].** Replace four full expert matrices with one matrix plus per-expert channel scales and offsets. This is cheaper but less expressive than I021. Retrain and compare expert specialization through task scores, not similarity plots.
- **I023 — Fewer experts in cheap or low-value layers [A/R2].** Allocate 1/2/4 experts by layer rather than four everywhere. Distill into the heterogeneous model. Check whether storage released from late layers is better spent on early recurrent capacity or the tokenizer.
- **I024 — Heterogeneous expert widths [A/R2].** Allow small general experts and larger difficult-task experts, with a training penalty proportional to measured cost. The router must not choose expensive experts everywhere. Evaluate latency tails, not only mean cost.
- **I025 — Multi-token routing commitments [S/R2].** Choose an expert for an entire operand, expression, or short span so its hot tiles can stay in RAM. Train explicitly with that commitment. Compare against per-token routing including reload cost and errors at span boundaries.
- **I026 — Parser-state-conditioned routers [S/R1].** Supply a few integer features indicating operand, operator, result, or explanation mode to the router. This can separate processing roles without expanding the residual width. Measure improvement on new wording and tools; no gold labels are available at inference.
- **I027 — Train routers on task outcomes [S/R1].** On training prompts only, compare a small set of alternative routes and distill successful choices into a cheap router. The deployed model performs one route. Reject teachers whose labels require the gold failure position at runtime; test entirely unseen prompts.
- **I028 — Single-expert student distilled from MoE [A/R2].** Collapse the ensemble capacity into a smaller dense student with richer training. It may lose quality but remove routing, archive diversity, and packing overhead. Compare equal answer latency against a reduced MoE, rather than assuming MoE is essential.
- **I029 — Route stability under quantization [S/R1].** During QAT, penalize route changes caused by small integer perturbations, concentrating on low-margin decisions. This aims to preserve useful decisions after export. Test full integer answers; a stable wrong route is still wrong.
- **I030 — Explicit domain router before generation [A/R2].** Use a tiny classifier to choose math, definitions, troubleshooting, or language generation paths. Each path receives only relevant code/weights. Unlike manual cartridges, selection is automatic and memory budgets cover all installed paths. Test misrouting and a fallback path.

## 9. Tokenization and output representations (I031–I040)

- **I031 — Vocabulary size optimized for answer time [A/R2].** Compare 256/512/1,024/2,048 pieces. Larger vocabularies shorten sequences but enlarge embeddings/head; smaller ones do the opposite. Rank by useful answer latency and total packed sectors, not tokens/s. Retrain every arm on the same text.
- **I032 — Numeric sublanguage with positional features [S/R2].** Keep language pieces but encode numbers as individual digits with explicit digit position, sign, and decimal markers. This avoids inconsistent number segmentation. Test unseen lengths, leading zeros, and repeated digits; more tokens may offset copy gains.
- **I033 — Base-100 numeric chunks [S/R2].** Represent pairs of digits with 100 fixed symbols, with explicit leading-chunk handling. It halves many numeric sequences relative to digit tokens but complicates copying across boundaries. Compare against I032 and operand handles on length-held-out data.
- **I034 — Typed numeric payloads outside the vocabulary [S/R2].** A learned token selects a numeric value or operand index carried in a side buffer. Numeric output bypasses language-token generation. Define how payloads enter recurrent state; formatted strings alone cannot be silently skipped if later reasoning depends on them.
- **I035 — Domain-weighted tokenizer training [A/R2].** Weight actual calculator questions, units, abbreviations, and concise explanations more heavily than story text when learning pieces. Keep a coverage fallback for arbitrary names. Measure both prompt and reply token counts plus general-chat degradation.
- **I036 — Digit-safe subword boundaries [S/R2].** Disallow merges that mix digits with neighboring operators or units while retaining language merges elsewhere. This makes parser transitions predictable. Test negative exponents, decimals, and compact expressions such as `2x`; compare against ordinary tokenizer training.
- **I037 — Learned output classes [A/R2].** Reassign the factored head's token classes using training statistics instead of fixed contiguous token IDs. Remap embedding indices consistently. Optimize class predictability and row locality together, then test class errors and conditional token errors separately.
- **I038 — Unequal output-class sizes [A/R2].** Put common tokens in small inexpensive groups and reserve larger groups for rare vocabulary. The average row count could fall, but worst-case decoding rises. Compare expected answer time and actual group metadata, not the idealized tree depth.
- **I039 — Byte escape for rare names [A/R2].** Keep a compact frequent vocabulary and use an explicit byte-spelling mode for unknown strings. That protects coverage without a large head. Train escaping/unescaping and exact text round trips; byte spelling is a slow exceptional path.
- **I040 — Separate semantic actions from surface text [S/R2].** Decode `convert`, `explain`, `compare`, `ask_missing`, or `answer_value` plus arguments, then render concise prose. Unlike boilerplate macro-tokens, the representation carries the answer structure. Measure task success and user usefulness against free-form generation.

## 10. Operands, copying, and structured tool selection (I041–I050)

The existing context-number constraint and trained pointer-head experiment are prior work. These candidates change the representation or extend its behavior rather than relabeling those baselines as new.

- **I041 — Whole-span copy actions [A/R2].** Select a start and length, then copy the complete original operand or name. A cursor emits exact characters without repeatedly predicting each digit. Budget source-text storage and either update state for copied tokens or train a dedicated span transition. Related: R10.
- **I042 — Typed operand records [S/R2].** Parse each number into value, source offset, unit, sign, and role candidates. The model chooses a record, not a raw token. Test irrelevant numbers, duplicate values in different roles, and numeric strings that are identifiers rather than quantities.
- **I043 — Operand-use bookkeeping [S/R1].** Track selected source records in a small bitset, with task-dependent rules allowing legitimate reuse. This can reduce accidentally repeating the first operand. Reject universal 'use each number once' rules: percentages and equations frequently need reuse.
- **I044 — Operator-first expression plan [S/R2].** Predict a tiny operator tree before filling operand leaves. The runtime validates arity and types while preserving subtraction/division order. Compare expression structure accuracy against left-to-right expression tokens, especially precedence problems.
- **I045 — Reverse Polish action stream [A/R2].** Generate operand pushes and arithmetic opcodes for a bounded stack machine. Parentheses disappear and stack-depth checks make malformed programs impossible. Compare action count and final answers with infix generation; correct syntax still does not imply correct intent.
- **I046 — Template retrieval plus learned argument binding [A/R2].** Choose from bounded calculation schemas such as percent change or weighted average, then bind prompt values. The template is a program, not a stored response. Test novel numbers, paraphrases, and out-of-template rejection.
- **I047 — Small semantic role tagger [A/R2].** Label prompt spans as quantity, source unit, destination unit, unknown, rate, or irrelevant. Feed these labels into the decoder. A small encoder/tagger may be cheaper than a larger generative model, but ambiguous language remains a failure case.
- **I048 — Deictic reference resolution [S/R1].** Resolve 'that answer', 'the first one', and 'do it again with 7' against a bounded table of prior operations. Store typed values and operation IDs rather than long text. Test superseded values and multi-turn edits.
- **I049 — Unit-attached operand copying [S/R2].** Copy a quantity as a linked value–unit object so the number cannot silently inherit a neighboring unit. Render value and unit together after execution. Test prompts with several incompatible quantities and repeated numbers.
- **I050 — Learn when an operand is missing [A/R1].** Train an explicit incomplete-request decision and identify the missing field. Ask a short specific question rather than inventing a value. Evaluate both avoided wrong answers and unnecessary clarifications on complete prompts.

## 11. Training objectives that add no deployed weights (I051–I060)

- **I051 — Full integer-path QAT [A/R1].** Include deployed residual precision, rounding, saturation, state updates, and output-head semantics during training. Distill the quantized execution, not latent float weights. Compare integer rollout quality against the present partial-QAT baseline. Related: R11.
- **I052 — Sequence-level teacher distillation [A/R1].** Train on concise, executable teacher answer sequences as well as logits. This can simplify the distribution the tiny student must represent. Measure loss of valid alternatives and generality, and score complete answers rather than only token loss. Related: R12.
- **I053 — On-policy correction distillation [A/R1].** Let the student generate training prefixes, then obtain teacher corrections for those states. This targets the states actually reached after mistakes. Hold prompt families out and compare with an equal-token ordinary distillation control. Related: R13.
- **I054 — Multi-teacher specialist distillation [A/R1].** Use separate math, concise-English, and explanation teachers, selecting by task and deterministic answer checks. The calculator receives one student. Compare against one teacher at the same accepted-token budget; agreement among teachers is not proof of correctness.
- **I055 — Exact-action loss weighting [A/R1].** Put more training weight on operand selection, operator order, termination, and tool choice than on fluent filler. Sweep bounded weights to avoid destroying prose. Measure final task success and malformed/overlong outputs.
- **I056 — Quantized margin objective [S/R1].** Encourage the correct action to exceed alternatives by a margin measured after integer rounding, rather than merely improving float likelihood. Test whether this protects export decisions without making uncertainty estimates overconfident.
- **I057 — Answer-length objective [A/R1].** Penalize unnecessary output steps while preserving verified task content. Distill short explanations and evaluate omitted assumptions or units. Unlike a runtime cap, this teaches the model to finish coherently within the budget.
- **I058 — Outcome-based preference training [A/R1].** Build preferred/rejected pairs from deterministic tool outcomes and concise answer checks. Try DPO or a simpler pairwise loss before any expensive reinforcement loop. Prevent reward hacking through empty answers or always choosing tools. Related: R14.
- **I059 — Auxiliary training heads removed at export [A/R1].** Add operand-role, unit-type, and task-intent supervision to intermediate representations, then discard the heads. Test whether their benefit survives removal. This adds training computation but no deployed classifier unless it proves useful at runtime.
- **I060 — Quantization curriculum [A/R1].** Gradually introduce low-bit weights, state precision, and discrete gates, ending with a substantial phase using the exact deployed format. Compare against training that format from the start. Avoid accepting a model whose apparent quality exists only before the final quantization step.

## 12. Exact and approximate mathematical services (I061–I070)

These extend the earlier function-list proposal with different numerical contracts and execution methods.

- **I061 — Dimension-checked quantities [A/R0].** Represent units as small exponent vectors and reject dimensionally invalid operations before evaluation. Multiply/divide propagate dimensions; addition requires agreement. Test rates, area, and derived SI units. Tiny metadata is plausible; language-to-unit interpretation remains separate.
- **I062 — Affine and reciprocal conversions [A/R0].** Store explicit rational scale and offset for temperatures, and separate reciprocal transforms for quantities such as fuel economy. Do not infer transformations from unit ordering. Validate exact reference cases and negative inputs; render approximation when needed.
- **I063 — Rational arithmetic with cross-cancellation [A/R0].** Represent fractions as numerator/denominator and cancel common factors before multiplication. Use explicit bounds and report overflow. Test whether 24-bit fast paths plus rare wider operations cover the intended domain; bounded integers cannot represent arbitrary rational results.
- **I064 — Decimal fixed-point quantities [A/R0].** Use integer mantissa plus decimal exponent for currency, measured values, and decimal input. Define rounding and scale alignment. Compare with binary fixed point and OS numeric routines on realistic workloads; format and arithmetic error must be distinguished.
- **I065 — Small-matrix solver [A/R0].** Add bounded 2×2/3×3 systems with pivoting or fraction-free elimination. The model supplies coefficients or selects stored values. Test singular and ill-conditioned cases, intermediate growth, and peak stack/RAM rather than only correct easy systems.
- **I066 — Bracketed numerical root finding [A/R0].** Use bounded bisection on a validated function and interval, with a fixed iteration cap. State when no sign-changing bracket exists. This offers useful nonlinear solving without a general CAS; discontinuities require additional checks.
- **I067 — Compact transcendental approximation library [A/R0].** Compare CORDIC, range-reduced polynomials, and small interpolated tables for the specific functions actually needed. Host-generate coefficients; publish supported ranges and maximum error. Time setup and wide arithmetic, not just iteration counts.
- **I068 — Integer probability and combinatorics [A/R0].** Provide binomial coefficients using cancellation, bounded permutations, and simple distributions with fixed-point probabilities. Test tail underflow and overflow explicitly. Avoid factorial intermediates when the final combination fits but factorials do not.
- **I069 — Uncertainty propagation [A/R0].** Carry optional error bounds with measured quantities and propagate conservative intervals through supported operations. Warn through the answer when a denominator interval crosses zero. The model explains a computed bound rather than inventing decimal precision.
- **I070 — Chemistry stoichiometry service [A/R0].** Parse bounded chemical formulae and balance small reaction systems with exact linear algebra. Use a compact element table for molar quantities. Test ambiguous notation, charge balance, and coefficient growth; no claim of a general chemistry reasoner.

## 13. Reliable decoding with bounded extra work (I071–I080)

- **I071 — Typed bytecode grammar [A/R1].** Constrain action decoding by stack types and operation arity, not only legal `<calc>` characters or allowed numbers. Precompute transitions. Test whether validity improves without excluding correct programs; interpretation errors remain possible.
- **I072 — Budgeted semantic repair [S/R1].** If a typed program fails validation, permit one targeted repair of the offending field instead of regenerating the whole reply. Preserve the rest of the program and cap retries. Measure repaired task success and worst-case latency against immediate clarification.
- **I073 — Risk-adaptive decoding effort [S/R1].** Spend extra candidate scoring only on noncommutative operations, ambiguous references, or unit changes. Easy well-typed actions stay greedy. Calibrate from training/validation examples and cap total extra steps; confidence alone is not correctness.
- **I074 — Verifier-ranked complete programs [A/R1].** Keep a tiny beam of short action programs and rank by execution checks, type consistency, and model score. Unlike operator-only branching, candidates may differ in binding or structure. Include state-copy and full execution cost; stop if beam overhead exceeds the target budget.
- **I075 — Exact class-head search [A/R0].** For a properly normalized class-factored distribution, search classes until their probability upper bounds cannot beat the best token. Greedily choosing the top class need not produce the global top token. Compare exact search against the current semantics; confirm normalization before using a bound.
- **I076 — Parser-derived output shortlists [A/R0].** Score only rows allowed by the current typed action state, using a precomputed row map. This extends the existing number constraint to every action field. Preserve the intended probability semantics and avoid renormalizing differently without evaluation.
- **I077 — Adaptive output precision [S/R1].** Compute coarse logits first and refine close candidates with extra stored precision. Bounds must guarantee exact top-1 if advertised as exact; otherwise train and evaluate it as an approximation. Test whether refinement is rare enough to repay duplicate storage and branching.
- **I078 — Non-neural n-gram draft [A/R1].** Propose common continuations from a tiny table, then verify with the model. Standard speculative decoding gains depend on cheap multi-token verification; a serial eZ80 recurrence may provide none. Keep this conditional and benchmark before enlarging the draft table. Related: R15.
- **I079 — Independent termination decision [S/R1].** Train a small finish/continue output alongside semantic actions so the runtime knows when the answer is complete. It can reduce needless language generation without cutting an expression midstream. Test premature endings and redundant continuations.
- **I080 — Task-conditioned repetition handling [A/R1].** Detect repeated prose clauses while exempting repeated digits, algebraic terms, and valid tool loops. Prefer a bounded stop/repair rule to blanket token penalties. Evaluate legitimate repetitions as negative controls.

## 14. Attention, recurrent state, and dialogue memory (I081–I090)

- **I081 — Asymmetric KV quantization [A/R1].** Test low-bit keys and values with different grouping axes, keeping a small recent high-precision region if useful. Count scale metadata, unpack work, and attention error. KIVI motivates the asymmetry but its GPU results do not transfer directly: R16.
- **I082 — Prompt-only attention memory [S/R2].** Keep attention keys for user prompts and tool facts while summarizing generated prose in recurrent state. This reduces KV traffic, but alters the model and must be trained that way. Test follow-up questions about an earlier explanation.
- **I083 — Local window plus pinned facts [A/R2].** Allocate a short recent-token window and a few explicitly pinned operand/name tokens. Fixed metadata determines eviction. Test distractors and obsolete facts; pins must be invalidated when the user corrects them.
- **I084 — Relative position bias by integer lookup [A/R2].** Add a small signed distance-bias table to attention scores, since the checked model lacks positional encoding. Train the bias rather than bolting it onto a checkpoint. Test repeated digits and ordered operand copying against the position-free control. Related: R17.
- **I085 — Narrower attention keys [A/R2].** Reduce key/query width independently of value or residual width. Scores get cheaper without necessarily shrinking all retrieved content. Sweep key dimensions 8/16/32/64; include projection, cache, and softmax time.
- **I086 — Hard or few-position attention [S/R2].** Train attention to retrieve one or a few source positions and use integer selection instead of a full weighted sum. Useful for exact copying, less expressive for language. Compare with ordinary attention and typed operand records at equal compute.
- **I087 — State quantization with error carry [S/R2].** Maintain a small residual accumulator for recurrent updates that would otherwise round to zero. This can preserve slow changes without making all state wide. Analyze drift and overflow, then test long streams and repeated resets.
- **I088 — Two-timescale dialogue state [S/R2].** Update a slow summary state at turn boundaries and a fast token state continuously. The slow state can hold task context without retaining every token. Train resets and corrections explicitly; budget both states and the summary update.
- **I089 — Intent-aware context compression [A/R1].** Reduce completed turns to typed facts and operations, retaining raw text only when the user requests textual recall. This differs from caching the whole prefix. Test errors introduced by the compressor and ambiguous references across turns.
- **I090 — Recurrent state repair after edits [A/R0].** Save sparse state checkpoints during prompt ingestion, then replay from the nearest valid checkpoint after a user edits earlier text. This supports fast correction without stale state. Compare checkpoint RAM against recomputation time; never reuse a state from a changed prefix.

## 15. eZ80 arithmetic kernels (I091–I100)

- **I091 — Fused packed-INT4 MLT kernel [A/R0].** Unpack two signed nibbles per flash byte directly into a hand-written multiply-accumulate loop. Compare against unpack-to-RAM and dense INT8 MLT on real shapes. Sign extension, per-group scaling, and nibble order are part of correctness.
- **I092 — Reused small subset-sum tables [A/R0].** Revisit T-MAC-style low-bit products with eZ80 assembly and 2/4-element input groups, reusing tables across output rows. Include table construction in timing. No SIMD or shuffle instruction is assumed. This materially differs from E035's C prototypes. Related: R18, R19.
- **I093 — Bound-proven 24-bit accumulators [A/R0].** Replace software 32/64-bit arithmetic only where the actual operand ranges prove safety. For 256 signed INT8 products bounded by 127, the absolute sum is at most 4,129,024, within signed 24-bit range; bias and residual additions need separate bounds. Test worst cases, not just typical tensors.
- **I094 — Sixteen-bit partial sums [A/R0].** Accumulate short blocks in narrower registers and widen at known boundaries. A signed INT4×signed INT8 block of 16 products with magnitudes at most 8 and 127 is bounded by 16,256 before bias. Measure carry/widen overhead; do not apply this bound to uint8 activations unchanged.
- **I095 — Fused requantize/residual/clamp epilogue [A/R0].** Combine adjacent operations in one pass and avoid materializing large temporaries. Preserve the original rounding order unless retraining defines new semantics. Time complete layer execution and verify extreme signed values and ties.
- **I096 — Compile-time shift specialization [A/R0].** Generate separate routines for common known exponents rather than using a generic variable-width helper per output. Count code growth and instruction-fetch effects. The prior generic shift helper lost, so only measured specialization justifies revisiting it.
- **I097 — Multi-output register tiling [A/R0].** Reuse one loaded activation across two or more output accumulators. Choose the tile size around actual eZ80 register pressure. Benchmark spills and call overhead; a large tile can be slower than a simple row loop.
- **I098 — Shared-input projection fusion [A/R0].** Lay out gate and candidate weights, or Q/K/V weights, so one input traversal feeds several products. Preserve separate scales and accumulators. Test against independent kernels using archived weights and the real scratch-memory limit.
- **I099 — Zero-point correction hoisting [A/R0].** Where signed multiplication is implemented through unsigned MLT, precompute weight sums and apply algebraic sign/offset corrections outside the inner loop. Prove exactness for the chosen representation and accumulator width. Compare against the existing signed kernel, not plain C.
- **I100 — Shape-specialized generated assembly [A/R0].** Generate a small set of kernels for actual widths, row counts, and tails, with host-side autotuning of unroll factors. Count binary size and benchmark held-out layer shapes to avoid selecting a layout-specific accident. General NAS motivation: R20.

## 16. Memory layout, archive traffic, and scheduling (I101–I110)

- **I101 — Sector-aware model co-design [A/R1].** Choose group sizes and matrix dimensions together with AppVar packing so a mathematically smaller model does not waste more sectors. Search exact packing, including tables and code. Compare usable model capacity at fixed installed archive sectors.
- **I102 — Pin only reusable hot tiles [A/R0].** Spend RAM on blocks reused sufficiently often to amortize flash copies, not entire experts by default. Evaluate actual hit rates across complete turns and compare with spending the same RAM on KV capacity. Include copy setup and eviction.
- **I103 — Pipeline tile decompression with consumption [A/R0].** Use one or two bounded scratch tiles and decode immediately before computation. On a single eZ80, double buffering does not inherently overlap CPU work; keep it only if I/O behavior or simpler scheduling produces a measured benefit.
- **I104 — Weight layout matched to the access path [A/R0].** Keep output-major dense projections, input-major sparse down projections, and explicit block indices where needed. Avoid an expensive transpose at runtime. Benchmark actual flash read patterns and account for any duplicated layouts in archive.
- **I105 — Offline tensor lifetime planning [A/R0].** Reuse scratch ranges whose lifetimes do not overlap, including parser and inference temporaries. Produce a static peak-memory proof plus guards for stack high-water. This is a memory allocator change, not a neuron-cost visualization.
- **I106 — Eliminate allocations during decoding [A/R0].** Replace per-token dynamic buffers with a fixed arena and bounded token/action structures. This removes fragmentation and allocation variability. Verify malformed/long inputs are rejected or truncated deliberately rather than overrunning capacity.
- **I107 — Compact offsets for local structures [A/R0].** Use 16-bit offsets inside bounded blocks instead of universal 24/32-bit pointers, reconstructing addresses at block entry. Test whether fewer bytes and loads beat address reconstruction. Never truncate cross-sector addresses.
- **I108 — Lookup tables sized for the actual domain [A/R0].** Shrink exp/sigmoid/reciprocal tables using range reduction, symmetry, and interpolation, or enlarge only the hot ones into RAM. Measure max approximation error and full-model quality. An interpolation multiplication can cost more than a flash read. Related: R11.
- **I109 — Batched prompt ingestion [A/R0].** Process small prompt chunks so selected weights are reused while recurrent dependencies are respected. minGRU projections may batch even when state updates remain sequential. Count buffered intermediates and compare time to first useful output, not just decode speed. Related: R08.
- **I110 — Read-only archive execution phase [A/R0].** Open weight variables once for an inference phase and avoid archive-moving operations while their pointers are live. Reacquire pointers after any such operation. This reduces handle churn and invalid-pointer bugs; it does not require storing weights in RAM. Related: R21.

## 17. Data and training distribution (I111–I120)

- **I111 — Factorial task coverage [A/R1].** Cross operation, wording, sign, digit length, units, and distractor count in training rather than collecting many near-identical easy questions. Hold out combinations, not merely random rows. Compare task coverage against the same number of unrestricted examples.
- **I112 — Length extrapolation curriculum [A/R1].** Train progressively longer operands and dependencies while reserving unseen lengths for evaluation. Numeric handles may generalize better than raw digit generation. Measure exact-copy and complete-answer accuracy by length, but do not add an observatory plot feature.
- **I113 — Negation and operator-order pairs [A/R1].** Include matched requests whose answer changes under 'less than', 'subtracted from', 'not', or reversed source/destination units. Score the pair jointly so a model cannot pass by guessing the same operation twice.
- **I114 — Keypad-noise training [A/R1].** Add realistic missing spaces, abbreviations, doubled letters, and nearby-key errors without corrupting numeric ground truth. Include examples where the correct behavior is clarification. Compare robustness with the same model size and runtime parser.
- **I115 — Distractor-number curriculum [A/R1].** Train on dates, exercise numbers, labels, and irrelevant quantities mixed with operands. Randomize values independently of templates. This specifically tests whether legal-number constraints select the intended numbers rather than any available ones.
- **I116 — Minimal sufficient explanation targets [A/R1].** Prefer one correct reasoning step plus the answer over long teacher reasoning traces that exceed capacity. Compare final correctness and useful detail against both answer-only and long-rationale training. Shorter is not automatically more educational.
- **I117 — Multi-turn correction training [A/R1].** Include corrected values, revoked assumptions, switching units, and restarting a problem. Supervise the active facts after each turn. Test whether recurrent state retains stale values despite correct single-turn behavior.
- **I118 — Balanced replay after specialization [A/R1].** During math improvements, preserve a fixed replay mixture of definitions, language, and unknown-answer cases. Tune mixture on a separate development set. The existing arithmetic pivot damaged general chat, so compute that tradeoff explicitly.
- **I119 — Teacher difficulty matched to the student [A/R1].** Filter or rewrite training targets that require facts or reasoning beyond the intended calculator toolset. Keep hard but teachable examples. Compare against simply adding more difficult data at the same token budget. TinyStories motivates controlled data complexity: R22.
- **I120 — Distill multiple valid solutions [A/R1].** Preserve several semantically correct short programs for a problem rather than forcing one exact expression string. Use execution and domain checks when scoring them. Test that equivalent answers do not hide wrong units, assumptions, or accidental numerical coincidences.

## 18. Retrieval, knowledge, and alternative inference engines (I121–I130)

- **I121 — Compressed definition dictionary [A/R0].** Add exact, short explanations with synonym-to-entry mapping, separate from formula/constant lookup. A small intent model selects entries and a renderer handles wording. Measure total dictionary/index bytes and unsupported-query rejection.
- **I122 — Sparse lexical retrieval [A/R0].** Use a compact inverted index and fixed-point term scoring over short notes. It avoids storing dense document embeddings. Retrieve one or two entries, not long passages that consume the entire context. Compare retrieval accuracy and archive overhead.
- **I123 — Template-normalized semantic answer cache [S/R1].** Cache a verified operation schema keyed by intent and typed argument pattern, rebinding current operands on a hit. Do not return a previous numerical answer. Test false matches and conditions under which the cache must miss.
- **I124 — Prototype classifier instead of a generator [A/R2].** Learn a tiny prompt encoder and compare against a small set of intent prototypes. Use deterministic tool execution and rendering afterward. This gives a useful assistant with much less generative capacity; test paraphrase robustness and unknown intents.
- **I125 — Decision-tree intent router [A/R1].** Distill the task classifier into shallow trees over word/character features. Integer branches and table accesses may beat dense inference on the eZ80. Include tree storage, long worst-case paths, and adversarially similar requests.
- **I126 — Finite-state neural distillation [S/R2].** For a deliberately bounded task domain, cluster recurrent states and train transitions into a small automaton. Validate every supported action pattern and fall back outside the domain. State explosion is the main blocker; this is not a general LM replacement.
- **I127 — N-gram language shell around exact tools [A/R2].** Use a compact backoff language model or phrase grammar for surface realization after semantic execution. This may suffice for neutral short answers while saving neural cycles. Test grammatical variety, inappropriate fragments, and template coverage.
- **I128 — Learned program selector with exhaustive tiny execution [S/R2].** Have the model rank a bounded library of short programs; execute only type-compatible candidates. Task semantics must choose the answer, not merely numeric plausibility. Compare program-selection accuracy to autoregressive program synthesis.
- **I129 — Retrieval plus small residual LM [S/R2].** Let retrieval supply the facts and a very small model supply connective language or clarification. Train it to avoid modifying retrieved numbers and units. Count retrieved-text processing in latency; retrieval is not free context.
- **I130 — Separately installable domain packs [A/R1].** Distribute alternative complete small model/knowledge bundles that fit individually, rather than promising all domains simultaneously. This extends the earlier expert-cartridge idea to tokenizer, tools, and data allocation. Measure each installed pack's utility and clearly state what switching removes.

## 19. Calculator interaction and useful-answer latency (I131–I140)

- **I131 — Direct expression fast path [A/R0].** Recognize unambiguous arithmetic input and run the parser immediately, invoking the model only for interpretation or explanation. This bypasses both prompt and output neural passes. Test the boundary between expressions and ambiguous natural language.
- **I132 — Answer first, explanation on request [A/R1].** Return the verified value and units immediately, then generate explanation only if requested. Measure time to useful answer and the number of users/tasks needing a second step. This changes product behavior rather than pretending slower tokens became faster.
- **I133 — Editable structured operands [A/R0].** Show the interpreted operation with editable value/unit fields before optional explanation. Recompute edits without asking the LM to regenerate the expression. Test whether a user can catch a wrong binding quickly on the small display.
- **I134 — Prefix-state reuse while typing [A/R0].** Process stable completed input prefixes during idle time and retain the corresponding state. Edits invalidate the affected suffix. Measure perceived enter-to-answer latency, energy, and discarded work; never let background inference delay keypad input.
- **I135 — Cooperative inference and cancellation [A/R0].** Poll input at bounded kernel/tile boundaries so long replies can be stopped. Budget the polling overhead. Preserve the last coherent runtime state after cancellation and distinguish stopping output from completing a tool transaction.
- **I136 — Partial screen redraw [A/R0].** Update only changed text rectangles instead of redrawing the whole chat screen for each token. Benchmark rendering separately and as part of inference. Use the library's supported buffer modes consistently with model scratch storage. Related: R23.
- **I137 — User-visible ambiguity choices [A/R1].** When two interpretations are close, show concise soft-key choices such as which operand is the starting amount. This substitutes one keypress for repeated probabilistic search. Test the rate of unnecessary interruptions and actual task completion.
- **I138 — Bounded resume within a session [A/R0].** Save enough decoder state in RAM to pause a reply, inspect a result, and continue without re-encoding. Budget the snapshot; no cross-session persistence is assumed. Validate cancellation, edits, and stale-state invalidation.
- **I139 — Compact equation renderer [A/R0].** Render semantic math objects directly as readable fractions, powers, and matrices rather than generating verbose prose or ASCII instructions. This adds UI code but removes language tokens. Compare screen occupancy and answer comprehension.
- **I140 — Explicit fast/complete computation modes [S/R1].** Offer a small action-oriented model for fast tasks and a slower language path for broader requests, both within the installed budget. Make switching explicit or validated through I030. Compare total capacity against a single compromise model.

## 20. More speculative architecture/runtime combinations (I141–I150)

These are intentionally higher-risk proposals. They have bounded calculator implementations in principle; quality is unknown. No priority or novelty claim is made.

- **I141 — Progressive bit-plane inference [S/R2].** Store a coarse matrix plus refinement planes; train the model to work at several precisions. Refine only ambiguous action decisions. Distinguish certified bounds from learned confidence, and include plane-read overhead and worst-case latency.
- **I142 — Learn an explicitly additive expert codebook [S/R2].** Replace each full expert output with a sum of a few learned integer vectors selected by a cheap controller. This trains a new computation rather than re-running the catalog's activation-binarization experiment. Sweep codebook sizes and measure both controller cost and language capacity.
- **I143 — Semantic state transitions for tool results [S/R2].** Map a verified numeric result and its type directly into recurrent state through a trained small update, without replaying every rendered digit. This could remove tool-result token passes. Compare future reasoning and exact recall against full result-token ingestion.
- **I144 — Event-driven recurrent projections [A/R2].** Update matrix products from changes in input/state rather than recomputing all components. Train for temporal sparsity and keep exact cached accumulators where possible. Language states may change too much; measure changed-component count and total runtime. Related: R24.
- **I145 — Bit-serial selective precision [S/R2].** Train binary/low-bit channel groups whose dot products use small byte lookup tables and progressively more bit planes. The eZ80 has no assumed vector popcount; lookup and unpack costs are explicit. Compare with MLT before claiming a binary advantage. Related: R03, R09.
- **I146 — Learned rounding-resistant codes for operands [S/R2].** Encode operand identity with redundant discrete channels and a small error-correcting decoder. The aim is to preserve exact identity across quantized layers. Test unseen values and ensure the code does not merely memorize a finite training vocabulary.
- **I147 — Joint tokenizer/kernel architecture search [S/R2].** Search vocabulary, hidden width, head partition, group size, and packed layout together using measured eZ80 cost. A tokenizer that uses more tokens can still win if each step is much cheaper. Retrain finalists; a proxy score alone is insufficient. Related: R20.
- **I148 — Quantization-noise specialist student [S/R2].** Train a tiny correction module on systematic integer action errors while freezing a heavily compressed backbone. Run it only for bounded uncertain decisions. Compare with spending those bytes on a slightly wider backbone; avoid an unbounded two-model cascade.
- **I149 — Neural controller over a register machine [S/R2].** Use a very small recurrent controller to select register reads, arithmetic ops, tests, and output actions. Keep execution and values exact. Test composition of unseen program lengths and operands; familiar instruction sequences are not evidence of general reasoning.
- **I150 — Host search, calculator policy [S/R2].** Search many solution programs, routes, or model configurations on the Mac, then distill the chosen behavior into one bounded inference policy. The deployed policy cannot access gold answers or run host-scale search. Compare against equal training compute spent on ordinary distillation.

## 21. Additional deployment-first optimization candidates (I151–I160)

- **I151 — First-layer embedding/projection precomputation [A/R0].** If a first-layer gate/candidate projection depends only on token embedding, precompute its quantized output for every vocabulary item. This swaps MACs for flash reads, potentially at substantial storage cost. Preserve the exact arithmetic and test whether a partial cache for frequent tokens is better.
- **I152 — Fold constant affine transforms at export [A/R0].** Combine truly adjacent linear/bias/scaling transforms where no nonlinear rounding boundary intervenes. For quantized boundaries, either prove equality or retrain with the folded contract. Count increased weight range and required precision; algebra over real numbers is not enough.
- **I153 — Precomputed row addresses and loop bounds [A/R0].** Expand packed matrix descriptors into a small RAM table at model load, removing per-token division, multiplication, and address decoding. Measure startup time, RAM bytes, and total tokens required to break even.
- **I154 — Exact hierarchical top-k selection [A/R0].** Replace a full sort with block-local candidate lists or selection thresholds, while preserving pre-clamp ordering and index tie breaks. Do not use saturated uint8 bins when they erase the ranking. Benchmark full 256-to-32 selection and adversarial ties.
- **I155 — Streaming attention normalization [A/R0].** Process keys in blocks with bounded temporary storage, maintaining a running maximum and rescaled sum. Integer rescaling can change rounding, so define the new reference explicitly. Compare with two-pass attention; for a 128-token cache the simpler path may win.
- **I156 — Compiled tool-output state machine [A/R0].** Replace repeated tokenizer/parser scans with byte-class tables and incremental transitions carried across token boundaries. Account for tokens containing several characters. Compare against the current constraint engine on malformed input and nontrivial token segmentation.
- **I157 — Cold code separated from hot inference [A/R0].** Move installers, diagnostic formatting, and rarely used math services out of the hot execution footprint where the toolchain permits it. Keep a small active runtime and resolve calls safely. Measure code size and actual fetch behavior; no unsupported overlay mechanism is assumed.
- **I158 — Shared normalization statistics [S/R2].** Train grouped or fixed-scale normalization that avoids expensive per-token global reductions and reciprocal-square-root work. Compare against a norm-free or fixed-affine control. This is a retrained numerical design, not an exact replacement of RMSNorm. Related: R11.
- **I159 — Minimal complete assistant floor [A/R2].** Train a 50K/100K/250K-parameter controller with exact math tools and deterministic rendering, then grow only when task failures justify it. This is a real alternative to porting the 4.4M model first. Benchmark success, bytes, and time at every size.
- **I160 — Flash-budget allocation by utility [S/R2].** Treat weights, tokenizer, exact services, retrieval entries, and caches as competing uses of the same sectors. Sweep several complete bundles rather than optimizing model perplexity in isolation. Measure useful task completion per installed byte and per second; keep a broad-language bundle as a control.

## 22. Experiment menu for the owner's machine

These are proposed experiment specifications, not scripts that already exist and not jobs started during this research pass. The broad catalog is deliberately larger than the first experiment wave. There is no need to run every Cartesian combination: screen individual mechanisms, then combine survivors and check interactions.

### 22.1 Common measurements and decision rules

**Freeze two starting points:** the current E048 integer/decode baseline and a deliberately tiny fresh controller baseline. Record checkpoint/tokenizer/export hashes, actual code revision, runtime mode, and total installed sectors. Report existing selection-set results as development evidence; reserve a new final test set by template/wording/number length rather than repeatedly optimizing the same 133 rows.

Every candidate reports:

- Correct complete answers, correct operand binding, correct operator/order, valid programs, appropriate unknown/clarification behavior, and general-language task scores where applicable.
- Packed bytes and occupied sectors; peak RAM including stack, scratch, KV, UI, and decompression; code bytes; prompt length and output actions/tokens.
- `[host]` training and float evaluation, `[host-int]` deployed integer evaluation, `[CEmu-standin-rom]` correctness/timing, and eventually `[device]` timing. Never substitute host throughput for calculator throughput.
- Prompt ingestion time, first useful answer time, full answer time, and latency tail on the same fixed task set. For a renderer or action model, words/s or tokens/s alone is misleading.

**Proposed screening thresholds, not measured results:** for an exact implementation optimization, require zero mismatches and at least 10% full-workload speed improvement or 10% memory reduction. For a model-changing speed candidate, start with at least 20% answer-latency reduction at no more than two percentage points lower task success; for a quality candidate, seek at least five points higher task success inside the same deployment budget. These are initial decision thresholds, not permanent project restrictions. A small specialist may be worth retaining even if it fails the general-chat threshold. Always inspect paired regressions and confidence intervals; a small test set cannot establish a two-point difference reliably.

Run three seeds for training finalists and use 31 timing repetitions when practical. Keep the first screen inexpensive, measure throughput, then choose a full training budget. Do not quote a fixed duration before the Mac throughput probe. No paid service or new hardware is needed for the initial experiments.

### 22.2 Thirty-two experiment families

| Family | Candidate IDs | First arms | Main falsification or decision |
|---|---|---|---|
| M01 Storage precision | I001–I004, I010 | Current INT4; mixed 4/8; mixed 2/4/8; trained ternary | Reject formats that exceed sector capacity or lose quality without a useful speed/size tradeoff |
| M02 Codebook storage | I005–I009 | Uniform INT4; scalar codebook; block codebook; low-rank repair | Count all codebooks, indices, and runtime work; determine whether any beats equal-byte INT4 |
| M03 Width/depth | I011–I012 | Width 96/128/160/192, several depths, equal text budget | Find useful answers at the smallest measured cost; do not pick by parameter count alone |
| M04 Sharing | I013, I021–I022 | Untied; adjacent tied; global basis plus deltas; modulation | Does sharing free sectors without requiring so much extra depth that latency loses? |
| M05 Mixing structure | I014–I017 | Dense minGRU; grouped; low rank; short convolution; diagonal state | Compare memory, operator accuracy, and long-turn recall at matched cycles |
| M06 Discrete recurrence | I018–I019, I087–I088 | Ordinary gate; discrete gate; mixed-precision lanes; error carry | Reject state drift or long-context collapse even if short prompts pass |
| M07 Expert allocation | I023–I025 | Uniform experts; fewer late experts; heterogeneous widths; span routes | Evaluate archive fit and worst-case latency, including weight reloads |
| M08 Better routers | I026–I029 | Frozen; state-conditioned; outcome-distilled; stability-trained | Out-of-template task gains must survive integer export without oracle information |
| M09 Tokenizer | I031–I039 | Several vocab sizes; digit-safe; base-100; payload representation | Rank by seconds/answer, total sectors, and exact name/number reproduction |
| M10 Action representation | I020, I040, I044–I046 | Text; tree; postfix; template ID plus arguments | Compare useful task success, number of neural steps, and unsupported task behavior |
| M11 Copy/binding | I041–I043, I047–I050 | Current constraint; whole-span; typed records; role tagger | Test irrelevant numbers, duplicate values, and missing information, not just easy copying |
| M12 Distillation | I052–I054, I119–I120 | Logits; sequence; on-policy; specialist teachers | Equal accepted-token and compute budgets; assess complete answers and language retention |
| M13 Integer training | I051, I056, I060 | Current QAT; full integer-path QAT; margin; curriculum | Improvement must appear in integer free-running outputs, not only teacher-forced float loss |
| M14 Task objective | I055, I057–I059 | CE; action-weighted; short-target; pairwise preference | Reject empty/over-short answers and reward exploits despite higher training scores |
| M15 Robustness data | I111–I118 | Balanced templates; length curriculum; noise; distractors; replay | Measure novel template and held-out-length gains with no arithmetic/general-chat collapse |
| M16 Typed tools | I061–I064 | Bare values; dimensions; affine/reciprocal conversions; rational/decimal | Exact reference agreement, bounded overflow handling, correct unit semantics |
| M17 More exact services | I065–I070 | One bounded service at a time | Utility gained versus code bytes and latency; characterize numerical error where approximate |
| M18 Decoder validity/repair | I071–I074 | Existing constraints; typed actions; one repair; tiny program beam | Gains must repay execution and state-copy cost; no unlimited retry loop |
| M19 Output-head cost | I037–I038, I075–I077 | Current classes; learned classes; exact class search; shortlist/refinement | Preserve or explicitly redefine distribution semantics; measure rows actually scored |
| M20 Cheap draft/stop | I078–I080 | Greedy; n-gram draft; finish head; task-aware stopping | Speculation must beat serial verification including failed drafts; track truncation errors |
| M21 Attention memory | I081–I086 | Current KV; low-bit KV; prompt-only; pinned facts; narrow keys | Reduce RAM/time without losing ordered copying or later reference accuracy |
| M22 Packed kernel | I091–I092 | INT8 MLT; fused INT4; unpacked INT4; small-table assembly | Bit-exact full-layer timing including table build, group scales, flash reads, and setup |
| M23 Arithmetic kernel | I093–I100 | Narrow accumulators; fused epilogues; shift-specialized; register tiles | Prove range safety and time the real layer; reject speedups caused by changed rounding |
| M24 Archive/cache | I101–I104, I110 | Direct flash; hot-tile cache; compressed tiles; access-specific layout | Compare startup plus full turns and actual sector allocation; no fictitious DMA overlap |
| M25 RAM/prefill | I105–I109 | Static arena; compact offsets; smaller tables; chunked prompt ingestion | Peak live memory and time-to-first-answer, with edited/long prompts included |
| M26 Alternative engine | I121–I129 | Lexical retrieval; prototypes; trees; bounded automaton; language shell | Useful task completion and unknown-intent rejection inside a complete installed budget |
| M27 Interaction | I131–I140 | Direct expression; answer-first; edited fields; incremental prefill | Time and keypresses to a correct answer, plus idle work and cancel responsiveness |
| M28 Progressive precision | I141, I145, I148 | Fixed INT4; coarse-plus-refine; bit-serial; correction module | Cost of ambiguity/refinement must not erase savings; record worst-case time |
| M29 New execution model | I142–I144, I146, I149–I150 | Additive codes; tool-state transition; delta recurrence; register controller | Demonstrate unseen-task composition and integer stability; stop state/table explosion early |
| M30 Export and selection | I151–I156 | Projection cache; legal folding; precomputed addresses; exact top-k | Prove or explicitly retrain changed semantics; measure storage/work tradeoffs end to end |
| M31 Smallest useful bundle | I030, I130, I140, I159–I160 | 50K/100K/250K controllers; general tiny LM; specialist bundles | Identify a genuinely useful offline floor even if the current large student remains too slow |
| M32 Combined finalists | Survivors from all families | Best accuracy; best speed; smallest; balanced combined bundle | Re-evaluate interactions, exact packing, UI memory, and full calculator program before choosing |

### 22.3 Practical first wave, without discarding the rest

Start M22/M23/M24 alongside M31: they answer whether the existing model has a plausible execution path and establish a small useful fallback. Then run M01/M03/M04/M10/M11 to explore storage, model size, action count, and operand correctness. Run M12/M13/M15 on the strongest two architectures. Finally combine winners in M32. The remaining families stay available; they are not rejected just because they are not first.

For architecture search, a manageable initial screen is 12–24 configurations at one seed with a fixed token budget, followed by three-seed retraining of 3–5 finalists. That is an experiment-count proposal, not a time estimate. If more compute is available, widen the first screen and test more interactions rather than repeatedly tuning the existing selection set.

### 22.4 Evidence to bring back from experiments

For each run: exact config, seed, model/tokenizer hashes, training steps and tokens, held-out paired answers, packed manifest, integer traces for failures, peak-memory accounting, and timing CSV when a calculator kernel exists. A screenshot of a low training loss is not enough to decide whether a design will run on the calculator. Host-only training results are useful; mark hardware cost as unmeasured until the corresponding executable is timed.

## 23. Research sources and what transfers

Sources were checked on 2026-11-14. Papers support mechanisms, not predicted ECLIPSE speedups. The large-model/mobile/GPU setting of much of this work is different from an eZ80 with roughly 150 KB of RAM. The proposed calculator adaptations and experiment thresholds above are engineering hypotheses.

| Ref | Primary source | Relevant takeaway and transfer limitation |
|---|---|---|
| R01 | [AWQ: Activation-aware Weight Quantization](https://arxiv.org/abs/2306.00978) | Weight-only low-bit quantization informed by activations; motivates precision allocation. Its deployed kernels and accuracy are not evidence for eZ80 performance. |
| R02 | [Deep Compression](https://arxiv.org/abs/1510.00149) | Pruning, learned quantization, and entropy coding can be combined. Index bytes, decoding work, and random access can dominate on this target. |
| R03 | [The Era of 1-bit LLMs: BitNet b1.58](https://arxiv.org/abs/2402.17764) | Native ternary training is a concrete alternative to post-training conversion. Its model-scale results do not settle tiny-student quality. |
| R04 | [LUT-NN](https://arxiv.org/abs/2302.03213) | Learned centroids and lookup products replace some neural arithmetic. Encoding and table footprint must be charged to the calculator implementation. |
| R05 | [MobileLLM](https://arxiv.org/abs/2402.14905) | Provides architectural motivation for depth/width choices, embedding sharing, and block reuse. Sub-billion models are still far too large to deploy here directly. |
| R06 | [ALBERT](https://arxiv.org/abs/1909.11942) | Parameter sharing and embedding factorization reduce storage. Encoder-model results motivate a design search, not an unchanged causal-LM port. |
| R07 | [DeLighT](https://arxiv.org/abs/2008.00623) | Structured lightweight transformations are alternatives to uniform dense blocks. Actual integer data movement matters as much as ideal operation count. |
| R08 | [Were RNNs All We Needed?](https://arxiv.org/abs/2410.01201) | Minimal recurrent gates and parallelizable training motivate small-state models. Parallel scan training speed does not imply parallel single-token eZ80 execution. |
| R09 | [Scalable MatMul-free Language Modeling](https://arxiv.org/abs/2406.02528) | Multiplication-free recurrent language modeling is a real research direction. Adds, lookup, packing, and normalization still consume CPU cycles. |
| R10 | [Get To The Point: Pointer-Generator Networks](https://arxiv.org/abs/1704.04368) | Explicit source selection supports copying. Whole-span actions and numeric records here are further adaptations, not results from that paper. |
| R11 | [I-BERT: Integer-only BERT Quantization](https://arxiv.org/abs/2101.01321) | Integer nonlinear operations can form a complete inference path. The required eZ80 formats, widths, and rounding contracts must be designed separately. |
| R12 | [Sequence-Level Knowledge Distillation](https://arxiv.org/abs/1606.07947) | Training on teacher sequences changes the student's target distribution. Test concise calculator actions instead of assuming translation results transfer. |
| R13 | [On-Policy Distillation of Language Models](https://arxiv.org/abs/2306.13649) | Training from student-generated states can address its own errors. Adds host training work, not deployed teacher inference. |
| R14 | [Direct Preference Optimization](https://arxiv.org/abs/2305.18290) | Pairwise preferences can train a policy without a separate deployed reward model. Tool correctness and incomplete-answer penalties require careful pair construction. |
| R15 | [Fast Inference from Transformers via Speculative Decoding](https://arxiv.org/abs/2211.17192) | Draft/verify decoding can preserve a target distribution. Its efficient verification premise is not guaranteed for this serial recurrent CPU runtime. |
| R16 | [KIVI](https://arxiv.org/abs/2402.02750) | Keys and values can need different quantization treatment. Small-cache metadata and unpacking could erase the benefit here. |
| R17 | [T5: Exploring the Limits of Transfer Learning](https://arxiv.org/abs/1910.10683) | Relative-position bias provides a precedent for compact distance information. An integer table and its tiny-model effectiveness are local design questions. |
| R18 | [T-MAC](https://arxiv.org/abs/2407.00088), [official implementation](https://github.com/microsoft/T-MAC) | Low-bit products can use bit-oriented tables without full dequantization. Port the principle, not assumptions about SIMD/table-shuffle instructions. |
| R19 | [LUT-GEMM](https://arxiv.org/abs/2206.09557) | Another table-based low-bit multiplication design. Published GPU gains cannot be reused as eZ80 estimates. |
| R20 | [Searching for MobileNetV3](https://arxiv.org/abs/1905.02244) | Hardware-aware architecture search is preferable to abstract FLOP optimization. Here the objective must come from actual eZ80 kernels and installed sectors. |
| R21 | [Official CE toolchain fileioc API](https://ce-programming.github.io/toolchain/libraries/fileioc.html) | Defines OS-variable access and RAM/archive operations. Use supported APIs and revalidate pointer lifetime around archive-moving operations. |
| R22 | [TinyStories](https://arxiv.org/abs/2305.07759) | Restricted training complexity can make very small language models useful. Coherent stories do not establish calculator instruction-following or exact arithmetic. |
| R23 | [Official graphx API](https://ce-programming.github.io/toolchain/libraries/graphx.html) | Documents palettes, buffering, and partial redraw. Any display-memory reuse must respect the selected buffering mode. |
| R24 | [Delta Networks for Optimized Recurrent Network Computation](https://proceedings.mlr.press/v70/neil17a.html) | Temporal activation changes can drive sparse incremental computation. Language states may lack enough temporal stability to benefit. |
| R25 | [Official minRNNs implementation](https://github.com/BorealisAI/minRNNs) | Reference code for the minimal recurrence paper. Useful when comparing the project's recurrence to published definitions before training a replacement. |

## 24. Feasibility boundaries, interactions, and open choices

### 24.1 What is not being promised

- No current paper proves a broadly capable modern assistant can fit this calculator. A narrower exact-tool assistant has a much more plausible budget than importing a phone-sized LM.
- No GPU, vector ISA, hardware popcount, DMA overlap, external RAM, or Python-edition coprocessor acceleration is assumed. Such options need separate hardware evidence before entering the core plan.
- No extra-memory cartridge, network service, or tethered host is needed by the catalog's default deployment paths. External storage would create a different deployment target and should be discussed before relying on it.
- No 2–3 tokens/s forecast is made. A design that answers correctly through fewer neural steps can be useful even when its token rate is low.
- No experiment in this document repeats the excluded catalogs' near-binary check, oracle route sweep, dormant-neuron census, clamp/k diagnostic sweep, attribution graph, or visualization proposal. Their existing findings may motivate a new deployed mechanism, but the diagnostic itself is not listed as a new improvement.

### 24.2 Interactions that need combined tests

| Combination | Potential benefit | Failure to check |
|---|---|---|
| INT4 + hot-tile cache + fused unpack | Less flash traffic and fewer temporary copies | Unpack setup and cache misses can dominate |
| Weight tying + deeper/narrower model | More computation per stored byte | Fits flash but becomes too slow |
| Operand records + action decoder + renderer | Far fewer digit/prose generation steps | Incorrect semantic binding produces an exact wrong answer |
| Quantized KV + narrow attention | Lower RAM and score cost | Copy precision collapses on repeated or long operands |
| Span routing + cached expert tiles | Better locality over an expression | Wrong committed route cannot adapt within the span |
| Full QAT + progressive precision | Train for the actual coarse/refined execution | Different precision paths create recurrent-state drift |
| Retrieval + tiny controller + language shell | More factual utility per stored weight | Retrieval misses or misleading fragments replace fluent errors |
| Incremental prefill + editing + cancellation | Better perceived responsiveness | Stale state after an edit or stopped tool transaction |
| More services + fewer model weights | More exact task coverage | Parser/intent errors grow as tool choice gets harder |
| Better tokenizer + factored head | Fewer generation steps at manageable head cost | Larger tokenizer/head tables consume all saved archive space |

### 24.3 When to ask the owner

There is no owner-dependent blocker to documenting or host-testing these ideas. Full retraining is explicitly allowed. Bring a concrete choice back if a promising experiment requires hardware access, external storage, a change from standalone inference, a major reduction in supported tasks, or a substantially larger training run after throughput has been measured. Present measured costs and the competing alternatives, rather than asking for approval of an unspecified experiment.

The largest unanswered technical question is the end-to-end performance of the best packed integer kernel plus the actual selected model, UI, and parser. The fastest way to reduce that uncertainty is M22–M25 and a complete small-controller baseline in M31, while the broader research catalog remains open.

---

## 25. Comprehensive owner experiment checklist

Added 2026-11-14 at the owner's request. This section contains **116 experiment specifications: 20 discovery studies (D001–D020), followed by 96 implementation comparisons (T001–T096)**. The implementation comparisons expand all 32 families in section 22 and cover all 160 candidate ideas. A specification usually has several arms and seeds: 116 is not the number of training runs. The checklist is deliberately broad, including unconventional and potentially losing approaches.

**Status: all entries are proposed and unchecked. No experiment was launched while writing this checklist.** Historical measurements remain historical evidence, not completion of a new checkbox. Nothing here assumes that a new experiment runner or its flags already exist.

### 25.1 What can be reused, and what needs building

Checked directly in the main checkout on 2026-11-14:

| Existing component | What it supports | What it does not establish |
|---|---|---|
| `.venv/bin/python`, `build/S3-T19b/student_best.pt`, `datasets/stage3_tok_v1/tok_v1.model` | Files needed for a baseline reproduction are present | Dependencies, dataset identity, and successful execution were not checked by running an evaluation |
| `tools/measure_stage3_decode_modes.py` | Existing QAT/INT8/packed32 decode-mode evaluator with per-row records and optional partial smoke run | Does not implement arbitrary new datasets, model families, or the sweeps below |
| `train/train_stage3_teacher.py`, `train/distill_stage3_student.py` | Existing training entry points to adapt | New architectures/objectives need code, export support, and validation |
| `calc/bench_memory_regions`, `calc/stage3_kernel_bakeoff` | Existing CEmu microbenchmark implementations | New assembly candidates, realistic cache traces, and full runtime profiling need implementation |
| `tools/run_calculator_program_in_cemu.py` | Existing CEmu execution harness | A harness cannot time a model whose calculator implementation is incomplete |
| `calc/infer_stage3_chat/src/stage3_model.h` | Stage 3 header exists | This directory has no complete calculator executable implementation at this check; full Stage 3 timing is blocked on building it |

**Readiness codes used below:** **ADAPT** = an existing component can be extended but the specified experiment is not turnkey; **NEW** = new model/runtime/runner work is required; **INTEGRATE** = needs a complete candidate executable; **DEVICE** = needs the physical calculator. **H** = host training/evaluation; **I** = host integer execution; **C** = CEmu; **D** = physical device. These codes describe prerequisites, not successful verification.

No new flag names or runnable commands are invented here. Before asking the owner to run a NEW/ADAPT item, prepare its runner, validate a small smoke run, and provide the actual command, expected resource use, and output directory. Training and emulator work can be automated on the Mac; the owner does not need to operate each arm manually.

### 25.2 Shared experiment contract

1. **Declare the question and rejection condition before running.** Use section 22's provisional thresholds where appropriate, or state a task-specific threshold. Correctness optimizations require exact equivalence; architecture changes require quality evaluation, not identical old-model outputs.
2. **Preserve comparisons.** Fix input data, seed, runtime mode, tokenizer where appropriate, and training exposure. If changing tokenizer, compare equal raw text as well as token budgets. If changing architecture, report both equal-data and equal-compute views where feasible.
3. **Use fresh discovery/development data.** Use the existing 133 rows only for reproduction and compatibility checks. Keep a new final test split untouched until finalists are selected. Group variants of the same template/problem into the same split.
4. **Suggested initial screening size:** 200 base prompts, at least 25 per task category included in the study. Perturbation studies can generate up to eight variants per base prompt; those are paired correlated examples, not eight independent samples. Use a smaller smoke subset first. These are proposed sample sizes, not guarantees of statistical power.
5. **Training screen:** one seed to reject obviously poor arms, then at least three seeds for serious finalists. Measure a short throughput run first; record actual steps, tokens, wall time, and peak host memory. Do not prescribe a fictitious completion time.
6. **Timing:** separate cold start, warm steady state, prompt processing, output processing, and tool/UI cost. Use 31 repetitions when practical; report median, range, and dispersion. Include a mixed workload and difficult inputs, not only one hot loop.
7. **Record per-example results.** Preserve predictions, expected semantics, correctness, errors, operation counts, and timing, with hashes of the underlying inputs. Evaluate unit/role correctness, not only numerical equality on values where incorrect programs can accidentally agree.
8. **Report capacity honestly.** Include code, tokenizer, tables, quantization scales, indices, archive-sector waste, RAM scratch, stack, UI, and cache storage. A model-only byte count is not an installable bundle.
9. **Selection is not a compulsory speed threshold.** Retain the nondominated quality/latency/storage choices. A slower specialist can remain useful. Do not delete high-risk ideas merely because a different arm wins the first screen.
10. **Stop invalid experiments immediately.** Fix missing assets, scorer errors, overflow, and reference mismatches before interpreting accuracy or speed. Previously unsupported X40/X42/X45 conclusions are not valid inputs to experiment selection; see `PROJECT_DISCOVERIES.md` section 11.

### 25.3 Discovery studies: experiments that can generate more ideas

- [ ] **D001 — Data × capacity learning surface [H; ADAPT].** Compare approximate 50K/100K/250K/500K/1M-parameter students, keeping the current larger model as a reference. Use nested 10%/30%/100% subsets of the available training corpus, sampled by template family. Report equal-token and equal-host-compute results separately. **Return:** task-specific learning curves and training/validation gaps. **Decision:** data-limited, capacity-limited, optimization-limited, or still inconclusive; propose growth only where the curves support it.
- [ ] **D002 — Number-renaming consistency [H/I; ADAPT].** For each base problem, independently substitute valid operands of different lengths and digit patterns without changing its semantic operation. Include negative/zero values only when the task permits them. **Return:** correct operation, operand binding, and final result for each paired variant. **Decision:** distinguish number-pattern memorization from understanding; a robust operation with fragile digits suggests payload-based execution.
- [ ] **D003 — Wording × composition generalization [H/I; NEW].** Build four cells: familiar wording/familiar operation composition, new wording/familiar composition, familiar wording/new composition, and both new. Hold out full families. **Return:** task success and failed program structures in each cell. **Decision:** whether to improve the language front end, program composition, or both.
- [ ] **D004 — Equivalent numeric notation [H/I; ADAPT].** Express compatible quantities as integers, padded digits, decimals, words, and scientific notation; vary spacing independently. Preserve distinctions such as significant figures or identifiers where they matter. **Return:** tokenizer output, normalization changes, and answer equivalence. **Decision:** whether deterministic normalization can replace expensive retraining.
- [ ] **D005 — Long-session endurance [H/I; NEW].** Run 10/50/200-turn conversations with topic switches, corrections, irrelevant turns, and explicit resets. Compare deployed integer state to the corresponding higher-precision execution under the same reset contract. **Return:** first failure turn, state range bounds, stale-fact errors, peak memory, and latency growth. **Decision:** test a state-format or reset redesign if errors accumulate with session length.
- [ ] **D006 — Trace-driven cache break-even [I/C; NEW].** Capture actual weight-address requests and simulate 0/2/4/8/16/32 KiB caches before implementing finalists. Include cold starts and changing experts. **Return:** bytes copied/read, reuse distance, eviction cost, and measured time for the best two layouts. **Decision:** select useful cache capacity rather than assuming more RAM caching helps.
- [ ] **D007 — Precision allocation by component [H/I; ADAPT].** Vary recurrent state, residual stream, attention values, and intermediate outputs one component at a time. Use only formats with explicitly defined ranges; then test a few interactions. **Return:** exact task regressions, memory changes, and integer error growth. **Decision:** identify where bits buy capability rather than treating every tensor alike.
- [ ] **D008 — Full request cost decomposition [C; INTEGRATE].** For prompt lengths 8/32/64/128 tokens and short/long outputs, separate load, tokenizer, prefill, recurrent work, FFN, head, constraints, tools, and rendering. **Return:** exclusive phase timings plus a total that reconciles with the full request. **Decision:** which optimization families can materially change user-visible speed. Use component benchmarks only as interim evidence.
- [ ] **D009 — Minimum model by task [H/I; ADAPT].** Evaluate small models separately on arithmetic interpretation, conversion, definitions, corrections, explanation, and open-ended text. Give each task its own success criterion. **Return:** the smallest successful size per task and unsupported-task behavior. **Decision:** whether a collection of tiny specialists is preferable to one general model.
- [ ] **D010 — Semantic output versus prose [H/I; NEW].** Train matched models on prose, postfix programs, and typed answer objects using the same underlying tasks. Score semantic answers independently of wording. **Return:** quality, generated steps, model size, and estimated then measured rendering cost. **Decision:** quantify the model capacity spent on language realization.
- [ ] **D011 — Cheap-feature task predictability [H; NEW].** Compare character/word features plus linear classifier, shallow tree, and small neural encoder for task/operand-role prediction. **Return:** held-out wording accuracy, abstention quality, bytes, and estimated operation counts. **Decision:** determine whether some neural layers can be replaced by a small front end.
- [ ] **D012 — Representation lower bounds [H; NEW].** Train small classifiers to choose operations from raw text versus structured quantities and role labels supplied by an independently checked parser. This is an upper-bound study of front-end quality, not deployable oracle input. **Return:** the gap between the two inputs. **Decision:** whether investing in parsing is more promising than scaling the decoder.
- [ ] **D013 — Knowledge placement crossover [H/I; NEW].** Compare memorizing a fixed set of definitions in weights, retrieving them from a compressed index, and using a hybrid, at equal total installed-byte budgets. Test paraphrases and unknown entries. **Return:** factual accuracy, lookup/generation steps, and complete storage accounting. **Decision:** where additional facts should live.
- [ ] **D014 — Constraint exclusion audit [H/I; ADAPT].** On a fresh labeled set, identify correct actions excluded by the deployed number/grammar constraints, including implicit constants and inferred quantities. **Return:** exclusions, false allowances, and empty-set events. **Decision:** distinguish model failures from a constraint that makes the right answer unreachable.
- [ ] **D015 — Search benefit versus verification cost [H/I; NEW].** Compare 1/2/4 candidate programs with executable checks and the same time budget, using only information available at inference. **Return:** gains, regressions, candidate diversity, verification steps, and state-snapshot bytes. **Decision:** whether inference-time search is worth supporting at all.
- [ ] **D016 — Fixed-point resolution horizon [I; NEW].** Feed controlled repeated small updates and alternating-sign updates into each recurrent cell, then confirm findings on natural conversations. **Return:** lost updates, drift, saturation, and recovery after reset for several formats. **Decision:** whether error carry, slower decay, or wider state is justified.
- [ ] **D017 — Token and phrase cost distribution [H/I; ADAPT].** Count prompt and answer pieces by task, including boundaries and injected results. Evaluate alternative encodings offline before retraining. **Return:** total neural steps per completed task and the fraction attributable to formatting, digits, and useful semantic decisions. **Decision:** which representation changes offer substantial savings.
- [ ] **D018 — Train-time versus test-time compute [H/I; NEW].** Compare longer training of a smaller model, shorter training of a larger model, and bounded inference search. Use separate fixed-training-budget and fixed-answer-latency comparisons. **Return:** quality/cost tradeoffs. **Decision:** whether more Mac experimentation can permanently reduce calculator work.
- [ ] **D019 — Real user request distribution [H; NEW].** Assemble a separate collection of tasks the owner actually wants to do, covering ordinary, awkward, and unsupported requests. Annotate acceptable answers and tolerable delays before scoring. **Return:** task frequencies and weighted utility alongside unweighted category scores. **Decision:** direct the next ideas toward actual usefulness without hiding rare catastrophic failures.
- [ ] **D020 — Resource exchange study [H/I, then C; NEW].** Build budget-matched bundles that exchange one unit of storage or RAM among weights, vocabulary, retrieval, tools, and caches. Use D008/D009/D013/D017 evidence to choose plausible exchanges. **Return:** actual sector/RAM changes and task utility per bundle. **Decision:** identify where the next available kilobyte would do the most good.

D001–D020 are related to the 160 proposals but ask broader discovery questions. They do not add the excluded observatory's visualization, neuron-attribution, dormant-neuron, oracle-route, or clamp/k diagnostic experiments.

## 26. Detailed implementation comparisons: all 32 families

Each family contains three concrete comparison specifications. Within a checkbox, screen individual changes before combining them; grouped ideas are not permission to change all variables at once. Unless specified otherwise, every learned change requires H and I evaluation before C timing, and every exact kernel requires integer-reference agreement before timing. Candidate IDs provide traceability to sections 6–21.

### M01 — Storage precision (ADAPT/NEW; H → I → C)

- [ ] **T001 — Precision allocation.** Compare current packed INT4 with row/group 4/8-bit and 2/4/8-bit allocations under the same sector budget. Start with a small set of sensitive matrices rather than an exhaustive assignment search. Return quality, metadata bytes, decoding work, and installed sectors. **Ideas:** I001.
- [ ] **T002 — Native low-bit training.** Train matched ternary and asymmetric four-level students; compare equal parameters first, then equal packed bytes with an INT4 control. Return quality after integer export and actual add/shift/MLT kernel costs. **Ideas:** I002, I003.
- [ ] **T003 — Exceptions and scales.** Separately sweep high-precision exception budgets of 0/0.1/0.5/1% of weights and group sizes 16/32/64/128; then test the best pair with scale compression. Count indices, exponent tables, and random accesses. **Ideas:** I004, I010.

### M02 — Codebooks and compressed corrections (NEW; H → I → C)

- [ ] **T004 — Scalar versus vector codes.** Compare uniform INT4, sixteen-entry learned scalar tables, and short-subvector codebooks with 8/16 centroids. Match total bytes and include input encoding/table construction in runtime cost. **Ideas:** I005, I006.
- [ ] **T005 — Shift alphabets and low-rank repair.** Separately compare a shift/add weight alphabet and INT4 plus rank-2/4/8/16 repair against uniform INT4. Retain a combined arm only after either wins individually. Return intermediate-buffer size and added operations. **Ideas:** I007, I008.
- [ ] **T006 — Random-access lossless blocks.** Try independently compressed 256-byte/1-KiB/4-KiB tiles with a raw-block escape. Return worst-case encoded size, index bytes, cold/warm decode cost, and whole-turn time. Reject streams requiring full preceding-matrix decompression. **Ideas:** I009.

### M03 — Width and depth (NEW; H → I, finalists C)

- [ ] **T007 — Deep/narrow screen.** Explore widths 96/128/160/192 with 4/6/8 layers, rejecting shapes that cannot fit before training. Use a fixed raw-text budget. Return task quality, parameter bytes, and calibrated kernel-based costs. **Ideas:** I011.
- [ ] **T008 — Shallow/wide counter-control.** Explore 2/3/4 layers at widths 192/256/320 only when their complete bundles fit. Match cost against T007 finalists. Return whether fewer layer transitions repay larger matrix work. **Ideas:** I012.
- [ ] **T009 — Resolve the shape winner.** Retrain the best deep/narrow and shallow/wide arms with three seeds and comparable optimization budgets, then time complete integer implementations. Return uncertainty and quality/latency tradeoffs rather than a single-seed winner. **Ideas:** I011, I012.

### M04 — Parameter sharing (NEW; H → I → C)

- [ ] **T010 — Layer sharing schedule.** Compare untied blocks, adjacent pairs sharing weights, and alternating reuse of two blocks. Keep layer-specific state and optional affine parameters explicit. Report storage savings separately from execution cost. **Ideas:** I013.
- [ ] **T011 — Shared expert basis.** Compare independent experts with a common base and rank-2/4/8 deltas. Measure whether the shared projection can actually be reused in the selected runtime. Return complete bytes and task accuracy. **Ideas:** I021.
- [ ] **T012 — Modulated shared expert.** Compare per-expert diagonal scales only, scales plus biases, and T011's best low-rank variant under equal bytes. Return expressive-capacity loss and full-layer timing. **Ideas:** I022.

### M05 — Cheap mixing (NEW; H → I → C)

- [ ] **T013 — Grouped versus low-rank projections.** Test 2/4/8 channel groups and ranks 16/32/64 in separate matched arms. Include required shuffles and cross-group mixers. Return copy/operation accuracy and measured data-movement cost. **Ideas:** I014, I015.
- [ ] **T014 — Causal convolution substitution.** Replace selected recurrent blocks with 3/5/9-tap causal mixers, testing dilation only after the basic version. Return dependency-length accuracy, ring-buffer RAM, and integer convolution time. **Ideas:** I016.
- [ ] **T015 — Diagonal multiscale state.** Compare fixed shift decays, learned shift decays, and minGRU with equal state bytes. Test delayed recall and corrections. Return whether reduced dense mixing still supports the target task range. **Ideas:** I017.

### M06 — Gates and state formats (NEW; H → I → C)

- [ ] **T016 — Discrete update gates.** Compare sigmoid gates with hold/replace gates and hold/half-blend/replace gates trained from scratch. Return update rate, quality, stability, and gate/update cost. **Ideas:** I018.
- [ ] **T017 — Two state lanes.** Compare uniform state precision to a small wider operand-memory lane plus low-bit language state; sweep the lane split at fixed bytes. Return exact number recall and general-language regression. **Ideas:** I019.
- [ ] **T018 — Error carry and slow memory.** Test error-carry state and turn-level slow state separately against the same baseline, then combine survivors. Use D005/D016 long-stream cases; return drift, RAM, and per-turn update cost. **Ideas:** I087, I088.

### M07 — Expert allocation (NEW; H → I → C)

- [ ] **T019 — Experts by layer.** Compare four experts everywhere with 1/2/4 allocations across depth, constrained by equal sectors. Return accuracy and whether savings should be reinvested in another layer. **Ideas:** I023.
- [ ] **T020 — Unequal expert widths.** Train small/large expert mixtures with several measured-cost penalty strengths. Return route-weighted mean and worst-case execution, including the fraction of tokens sent to expensive experts. **Ideas:** I024.
- [ ] **T021 — Routing commitment length.** Compare token, operand, and short-expression routing commitments with retraining. Return correctness at boundaries, expert tile reuse, reload cost, and latency tails. **Ideas:** I025.

### M08 — Deployable router learning (NEW; H → I → C)

- [ ] **T022 — Parser-state router input.** Add operand/operator/result/explanation indicators to routing only, then compare with a size-matched uninformative feature control. Return fresh-task correctness and the cost of producing the indicators. **Ideas:** I026.
- [ ] **T023 — Outcome router distillation.** Generate training-only route labels using a bounded set of alternatives, then train a single-pass router. Evaluate without gold failure positions or answers. Return gains on held-out families and runtime overhead. **Ideas:** I027.
- [ ] **T024 — Routing robustness versus removing routing.** Compare the baseline with a quantization-stability router objective, and separately a dense student distilled from the MoE. Return exported task quality at equal full-answer latency and bytes. **Ideas:** I028, I029.

### M09 — Tokenizer and number coding (NEW; H → I → C)

- [ ] **T025 — Vocabulary and domain weights.** Compare 256/512/1,024/2,048-piece tokenizers with ordinary and calculator-weighted training text, shortlisting with D017 before retraining. Return raw-text coverage, neural steps, full tokenizer/head size, and answer time. **Ideas:** I031, I035.
- [ ] **T026 — Numeric representations.** Compare digit positions, base-100 chunks, and typed numeric payloads with identical semantic tasks. Return unseen-length accuracy, formatting correctness, state-update costs, and new head/tokenizer bytes. **Ideas:** I032, I033, I034.
- [ ] **T027 — Boundary and rare-name handling.** Test digit-safe merge rules and a byte-escape path separately, then together. Return round-trip correctness on names/expressions and latency for rare strings, including tokens crossing parser boundaries. **Ideas:** I036, I039.

### M10 — Semantic action generation (NEW; H → I → C)

- [ ] **T028 — Prompt encoder plus action decoder.** Compare ordinary autoregressive text with prompt-once encoding and typed semantic actions. Render the same required answer content. Return success, prefill cost, decode steps, renderer bytes, and useful-answer time. **Ideas:** I020, I040.
- [ ] **T029 — Tree versus stack program.** Compare operator-first trees, postfix instructions, and infix expressions. Fix supported operations and bounded stack/depth limits. Return program structure accuracy, action count, and execution-memory use. **Ideas:** I044, I045.
- [ ] **T030 — Templates versus free programs.** Compare template selection plus binding with T029's best representation on in-template and novel compositions. Return coverage, correct rejection, and total program-library storage. **Ideas:** I046.

### M11 — Copying and binding (ADAPT/NEW; H → I → C)

- [ ] **T031 — Whole-span versus quantity-record selection.** Compare the current numeric constraint with start/length copy and typed operand records. Include duplicate values with different roles. Return exact copy, binding errors, source-storage bytes, and consumed neural steps. **Ideas:** I041, I042.
- [ ] **T032 — Roles and operand reuse.** Test a small role tagger and operand-use bookkeeping independently, with examples that legitimately reuse a value. Return unwanted reuse, prevented correct programs, and combined success after an interaction check. **Ideas:** I043, I047.
- [ ] **T033 — References, units, missing fields.** Add deictic reference resolution, value–unit linking, and explicit missing-field prediction in separate arms. Test corrections and ambiguous questions. Return clarification precision, resolved-reference accuracy, and runtime state size. **Ideas:** I048, I049, I050.

### M12 — Distillation recipes (ADAPT/NEW; H → I)

- [ ] **T034 — Logits versus sequences.** Compare existing token-level distillation, concise sequence targets, and a mixture at equal accepted data exposure. Return final-answer quality, valid alternative solutions, and language retention. **Ideas:** I052.
- [ ] **T035 — Student-prefix correction.** Compare ordinary teacher forcing with on-policy teacher corrections at matched training cost. Separate immediate wrong-action errors from accumulated-prefix errors. Return fresh free-running task success. **Ideas:** I053.
- [ ] **T036 — Teacher/source diversity.** Compare one teacher with task-selected specialists; separately test difficulty filtering and multiple valid solution programs. Control accepted data volume. Return semantic accuracy, training cost, and regressions; combine only individually useful changes. **Ideas:** I054, I119, I120.

### M13 — Training the deployed integer model (ADAPT/NEW; H → I)

- [ ] **T037 — Full integer-path QAT.** Add residual, state, and linear-output quantization to the existing QAT contract, with exact exported rounding definitions. Return integer rollout quality versus the partial-QAT control. **Ideas:** I051.
- [ ] **T038 — Post-rounding action margin.** Compare several bounded margin strengths against ordinary loss under identical precision. Return correct-action margins, confidence calibration, and complete answers after export. **Ideas:** I056.
- [ ] **T039 — Quantization schedule.** Compare exact format from initialization, staged bit reduction, and delayed state quantization. Allocate the same substantial final-format training phase. Return seed variation and integer quality, not the best pre-quantization checkpoint. **Ideas:** I060.

### M14 — Objectives and training-only auxiliaries (ADAPT/NEW; H → I)

- [ ] **T040 — Action and length weighting.** Separately sweep operand/operator loss weights and output-step penalties. Return task completion, omitted units/assumptions, answer length, and task latency. **Ideas:** I055, I057.
- [ ] **T041 — Outcome preference learning.** Compare CE-only, simple pairwise loss, and DPO using verified correct/incorrect short-program pairs. Include empty-answer and ambiguous-question controls. Return reward exploits and fresh-task gains. **Ideas:** I058.
- [ ] **T042 — Disposable auxiliary heads.** Train role/unit/intent auxiliaries separately and in a small combined arm; remove them at export. Return the deployed model's quality and confirm that no unwanted parameters or operations remain. **Ideas:** I059.

### M15 — Data robustness and retention (ADAPT/NEW; H → I)

- [ ] **T043 — Coverage and extrapolation.** Compare ordinary sampling with factorial task coverage and a length curriculum, using grouped held-out families. Return exact answers by unseen structure and length, not only average training loss. **Ideas:** I111, I112.
- [ ] **T044 — Hard language and distractors.** Add operator-order/negation pairs, realistic keypad noise, and irrelevant quantities in separate equal-size data arms. Return paired consistency and failures where correction should be requested. **Ideas:** I113, I114, I115.
- [ ] **T045 — Explanations, corrections, replay.** Test short sufficient explanations, multi-turn correction training, and replay fractions 0/25/50/75% independently. Return arithmetic gains and retained general-chat quality; choose the mixture from validation, not the final test. **Ideas:** I116, I117, I118.

### M16 — Numeric semantics (ADAPT/NEW; I → C)

- [ ] **T046 — Typed and nonlinear conversions.** Test dimension checking and explicit affine/reciprocal conversions against generated reference cases, including negative temperatures, compound units, and incompatible dimensions. Return exact results or declared approximation/error behavior. **Ideas:** I061, I062.
- [ ] **T047 — Rational arithmetic.** Compare naive bounded fractions, cross-cancellation, and selective wider fallback. Include cases where intermediates overflow but the simplified result fits. Return exactness, code size, peak stack, and worst-case execution. **Ideas:** I063.
- [ ] **T048 — Decimal fixed point.** Compare decimal mantissa/exponent arithmetic, binary fixed point, and supported OS arithmetic where available. Return rounding, range, error, conversion cost, and full temporary-memory use. **Ideas:** I064.

### M17 — Additional services (NEW; I → C)

- [ ] **T049 — Small systems and roots.** Implement and test bounded matrix solving and bracketed roots separately. Include singular systems, intermediate growth, discontinuities, and missing brackets. Return failure behavior and cost at the maximum allowed input size. **Ideas:** I065, I066.
- [ ] **T050 — Approximate functions and probabilities.** Compare table/polynomial/CORDIC choices for the required functions; separately test cancellation-based combinatorics and fixed-point probability routines. Return maximum error by domain, underflow/overflow behavior, code, and timing. **Ideas:** I067, I068.
- [ ] **T051 — Intervals and stoichiometry.** Independently test bounded uncertainty propagation and chemical balancing against checked references. Include interval singularities and unbalanceable inputs. Return usefulness versus installed bytes and worst-case computation. **Ideas:** I069, I070.

### M18 — Validity and bounded repair (NEW; H/I → C)

- [ ] **T052 — Typed instruction constraints.** Compare character/number constraints against type/arity/stack-aware action transitions. Return invalid-program rate, excluded valid programs, empty candidate sets, and constraint execution cost. **Ideas:** I071.
- [ ] **T053 — Targeted repair and effort allocation.** Compare no repair with one field repair, then test risk-triggered versus always-on repair at equal total step budgets. Return actual corrected answers, harmful repairs, and latency tails. **Ideas:** I072, I073.
- [ ] **T054 — Tiny program beam.** Compare widths 1/2/4 with fixed total execution caps and typed checks. Include recurrent/KV snapshots in RAM accounting. Return task gains per extra millisecond; never rank using hidden gold answers. **Ideas:** I074.

### M19 — Output-head work (ADAPT/NEW; H/I → C)

- [ ] **T055 — Class assignment and size.** Compare fixed groups, learned equal-sized groups, and unequal-sized classes trained with the same vocabulary. Return global token quality, group prediction errors, rows evaluated, and extra metadata. **Ideas:** I037, I038.
- [ ] **T056 — Exact search and legal shortlists.** Compare current class-first decoding with exact probability-bound search and parser-derived row lists. Define whether the target is the original distribution or an intentionally constrained one. Return equivalence and full head time. **Ideas:** I075, I076.
- [ ] **T057 — Coarse/refined output precision.** Compare fixed full precision with coarse scoring plus selective refinement. Verify bounds for exact variants; otherwise retrain/evaluate approximate variants. Return refinement frequency, stored bytes, and worst-case head cost. **Ideas:** I077.

### M20 — Drafting and stopping (NEW; H/I → C)

- [ ] **T058 — Small non-neural draft.** Test n-gram drafts of 1/2/4 tokens with correct target verification, including recurrent-state rollback. Return accepted length, verification cost, and total time; high acceptance alone is insufficient. **Ideas:** I078.
- [ ] **T059 — Explicit finish head.** Compare ordinary end-token prediction with a trained finish decision for complete semantic answers. Return premature stops, redundant continuations, and useful-answer latency. **Ideas:** I079.
- [ ] **T060 — Domain-aware repeat handling.** Compare no intervention, generic repetition penalties, and prose-only stop/repair rules. Include repeated digits, terms, and valid repeated actions. Return harmful suppression as well as prevented loops. **Ideas:** I080.

### M21 — Attention storage and retrieval (NEW; H/I → C)

- [ ] **T061 — KV bits and key width.** Independently sweep 8/4/2-bit KV formats and 8/16/32/64-dimensional keys, then test selected pairs. Include scales and recent high-precision regions. Return copy accuracy, RAM, unpack cost, and full attention time. **Ideas:** I081, I085.
- [ ] **T062 — What to retain.** Compare all-token KV with prompt-only KV and local-window-plus-pinned-facts designs, trained under each eviction policy. Return stale-fact errors, explanation recall, and long-turn performance at equal RAM. **Ideas:** I082, I083.
- [ ] **T063 — Position and sparse retrieval.** Test integer relative-position bias and hard/few-position attention independently. Return ordered-copy accuracy, repeated-digit errors, table bytes, and score/retrieval cost. **Ideas:** I084, I086.

### M22 — Packed multiplication (ADAPT/NEW; I → C)

- [ ] **T064 — INT4 unpack strategies.** Compare fused nibble unpack/MLT, unpack-to-RAM/MLT, and archived INT8 MLT on actual model shapes. Include signs, scales, tails, and cold copies. Return all output mismatches and complete-layer timing. **Ideas:** I091.
- [ ] **T065 — Small assembly subset tables.** Compare 2- and 4-input table groups with the best MLT control using comparable assembly effort. Include construction and flash accesses. Return total time, scratch bytes, and code size. **Ideas:** I092.
- [ ] **T066 — Distribution and layout robustness.** Repeat T064/T065 over dense/sparse activations, several alignments, actual matrices, and short/long output-row counts. Return the crossover map; do not choose one global kernel from a single favorable fixture. **Ideas:** I091, I092.

### M23 — Integer kernel engineering (ADAPT/NEW; I → C)

- [ ] **T067 — Accumulator widths.** Compare proven-safe 24-bit accumulation and 16-bit block partial sums with wider reference kernels. Test signed/unsigned ranges, extreme values, biases, and every widening boundary. Return exactness and cycles. **Ideas:** I093, I094.
- [ ] **T068 — Epilogues and corrections.** Separately test fused residual/requantization/clamp, constant-shift variants, and hoisted zero-point corrections. Preserve the declared rounding contract. Return end-to-end layer time and binary-size changes. **Ideas:** I095, I096, I099.
- [ ] **T069 — Register and projection reuse.** Sweep small output tiles, shared-input gate/QKV fusion, and shape-specialized unrolling. Inspect spills and compare complete layers, not only isolated inner loops. Return winning code size and held-out-shape timings. **Ideas:** I097, I098, I100.

### M24 — Archive layout and caching (ADAPT/NEW; I → C)

- [ ] **T070 — Actual sector allocation.** Compare layouts selected by byte size alone with sector-aware layouts, including all tables and metadata. Test installation in a disposable emulator state. Return occupied sectors, allocation failures, and stable model mappings. **Ideas:** I101.
- [ ] **T071 — Cache and decompression schedules.** Implement D006's best cache capacities and compare direct flash, hot tiles, and compressed single/double tiles. Charge every copy and decode. Return cold/warm full-turn latency and RAM. **Ideas:** I102, I103.
- [ ] **T072 — Layout and pointer lifetime.** Compare access-specific matrix layouts and one-time read-only phase setup against repeated handle/address resolution. Verify safe pointer reacquisition across archive-moving operations in the emulator. Return correctness, storage duplication, and speed. **Ideas:** I104, I110.

### M25 — Working memory and prompt ingestion (ADAPT/NEW; I → C)

- [ ] **T073 — Arena and offset layout.** Compare existing buffers with lifetime-planned static arenas and allocation-free decoding; separately test bounded local offsets. Return peak RAM including stack, guard violations, startup, and per-token overhead. **Ideas:** I105, I106, I107.
- [ ] **T074 — Table footprint crossover.** Compare small interpolated tables, direct flash tables, and larger RAM-resident tables for each used nonlinearity. Return approximation error, full-model quality, and cycles including interpolation. **Ideas:** I108.
- [ ] **T075 — Prompt chunks and edit replay.** Sweep chunk sizes 1/2/4/8 for compatible projections, and state checkpoints every 8/16/32 prompt tokens for edit replay. Return prefill/edit latency and peak buffered state; preserve causal recurrence. **Ideas:** I109, I090.

### M26 — Alternative engines and retrieval (NEW; H/I → C)

- [ ] **T076 — Dictionary/index/cache.** Compare direct compressed definitions, sparse lexical retrieval, and template-normalized semantic cache. Include unknown queries and operand rebinding. Return false hits, coverage, total bytes, and answer time. **Ideas:** I121, I122, I123.
- [ ] **T077 — Small non-generative controller.** Compare prototype classifiers, shallow trees, and bounded finite-state distillation on a declared task domain. Return held-out wording accuracy, abstention, worst-case branches, and state/table explosion. **Ideas:** I124, I125, I126.
- [ ] **T078 — Surface and program alternatives.** Compare n-gram language realization, learned selection among bounded programs, and retrieval plus a tiny residual LM. Keep tool/fact availability matched. Return useful task success, altered facts, code/weights/index bytes, and latency. **Ideas:** I127, I128, I129.

### M27 — Interaction and conversational state (NEW; H/I → C, optional D usability)

- [ ] **T079 — Fast answers and correction.** Test direct-expression bypass, answer-first output, editable operands, and structured equation rendering separately. Return time/key presses to a correct answer, misinterpreted fast paths, and optional explanation quality. **Ideas:** I131, I132, I133, I139.
- [ ] **T080 — Responsive incremental work.** Test idle-prefix processing, bounded cancellation, partial redraw, and in-session pause/resume independently, then together. Return discarded work, maximum input delay, state consistency after edits/cancel, and UI memory. **Ideas:** I134, I135, I136, I138.
- [ ] **T081 — Clarification and context compression.** Compare asking concise ambiguity choices with continued generation; separately test typed summaries of completed turns. Return needless interruptions, wrong commitments, corrected references, and memory retained per turn. **Ideas:** I137, I089.

### M28 — Progressive precision (NEW; H → I → C)

- [ ] **T082 — Coarse weight planes.** Train fixed low-bit and coarse-plus-refinement models at equal storage. Sweep bounded refinement criteria. Return coarse-only quality, refinement frequency, recurrent drift, and worst-case execution. **Ideas:** I141.
- [ ] **T083 — Bit-serial channels.** Compare MLT low-bit channels with byte-table bit-serial alternatives on actual supported eZ80 instructions. Return bit-plane handling, lookup overhead, quality, and full-layer cost. **Ideas:** I145.
- [ ] **T084 — Tiny error corrector.** Compare a compressed backbone plus a bounded correction module with a single slightly larger model of equal installed size. Return fresh integer-error corrections, harmful changes, triggering cost, and latency tail. **Ideas:** I148.

### M29 — Speculative execution designs (NEW; H → I → C)

- [ ] **T085 — Additive codes and numeric identity.** Train small-controller additive vector codebooks and redundant discrete operand codes in separate experiments. Return controller/table cost and unseen-value generalization; do not interpret memorized finite values as general copying. **Ideas:** I142, I146.
- [ ] **T086 — Direct result updates and deltas.** Compare token-by-token tool-result ingestion with a trained typed state update; independently compare full projections with event-driven delta updates. Return later-answer correctness, drift, changed-component rate, and measured work avoided. **Ideas:** I143, I144.
- [ ] **T087 — Program controller and host-trained search policy.** Test a small register-machine controller and policies distilled from host-side solution search. Evaluate unseen compositions without gold hints or host assistance at inference. Return bounded program steps, invalid actions, and generalization. **Ideas:** I149, I150.

### M30 — Export and runtime specialization (ADAPT/NEW; I → C)

- [ ] **T088 — Precomputation and folding.** Compare no cache with frequent-token and full-vocabulary first-projection caches; separately test only legally foldable affine chains. Return exactness, archive growth, lookup cost, and break-even workload. **Ideas:** I151, I152.
- [ ] **T089 — Addressing and selection.** Compare descriptor decoding per token with precomputed addresses, and sorting with exact hierarchical top-k. Include ties and pre-clamp values. Return setup/RAM cost and exact selected indices plus outputs. **Ideas:** I153, I154.
- [ ] **T090 — Streaming attention and constraints.** Separately compare two-pass versus bounded streaming normalization and repeated parsing versus compiled incremental transitions. Return declared integer semantics, quality/equivalence, malformed-input behavior, and total cost. **Ideas:** I155, I156.

### M31 — Smallest useful complete bundle (NEW; H → I → C)

- [ ] **T091 — Tiny controllers and domain paths.** Train approximate 50K/100K/250K controllers, with direct task routing and an optional slower language mode, under a shared installed-byte limit. Return success by task, misrouting, and true end-to-end latency. **Ideas:** I030, I140, I159.
- [ ] **T092 — Separate packs and resource allocation.** Compare complete installable specialists with a combined bundle; use D020 to allocate bytes among tools, retrieval, and neural capacity. Return unsupported tasks, actual installed sectors, and owner-weighted plus unweighted utility. **Ideas:** I130, I160.
- [ ] **T093 — Cold code and normalization.** Separately test toolchain-supported separation of cold code and retrained grouped/fixed-scale normalization. Confirm complete executable operation before measuring. Return code-fetch/runtime changes, model quality, and working-memory impact. **Ideas:** I157, I158.

### M32 — Interactions and final deployment (NEW/INTEGRATE/DEVICE; H/I → C → D)

- [ ] **T094 — Joint design and interactions.** Search a bounded set of tokenizer, architecture, head, and layout combinations using measured costs; run a 2×2 interaction test for the strongest independent changes before combining more. Return nondominated complete bundles and identify gains that disappear in combination. **Ideas:** I147, I160; all surviving families.
- [ ] **T095 — Complete emulator acceptance.** Build the selected model, tokenizer, tools, renderer, and UI together. Test cold install/start, scripted multi-turn use, numerical extremes, edited input, cancellation, and maximum supported context. Return integer-reference agreement, full request timing, stack/RAM high-water, installed sectors, and clean exit behavior. **Ideas:** all selected deployment candidates.
- [ ] **T096 — Physical-calculator transfer.** When hardware is available, run the already-verified same binary and workload on the target device. Record model/OS/hardware identity, available memory, outputs, and cold/warm timings separately from CEmu. Return emulator/device divergence and whether the chosen bundle is usable. Do not change the OS or alter the workload just to produce a favorable timing. **Ideas:** all selected deployment candidates.

## 27. Run order, stopping decisions, and result handoff

### 27.1 Dependencies and suggested batches

The following order limits wasted work without deleting any candidate. Discovery studies and kernel work can proceed independently when they do not compete for the Mac's training resources. Do not launch many concurrent MPS jobs without measuring the slowdown and memory pressure.

| Batch | Experiments | Dependency / why this batch exists |
|---|---|---|
| A: reproducible starting point | Existing E048 baseline reproduction, then D002–D004, D014, D017 | Confirm assets, scorer, tokenizer, and deployed decode semantics before comparing anything |
| B: actual CPU/storage limits | D006; T064–T075; T088–T090 where their components exist | Establish kernel, memory, and parsing costs; full Stage 3 integration is not required for every component test |
| C: discover model limits | D001, D003, D009–D013, D018–D019; T007–T009, T028–T033, T091 | Distinguish data/capacity limits and establish a useful tiny fallback |
| D: improve storage and architecture | T001–T027; T061–T063; T093 | Use B/C costs and quality evidence rather than raw parameter count |
| E: train better behavior | T034–T045; T052–T060 | Needs a chosen representation and provisional architecture; avoid expensive recipe sweeps for a doomed shape |
| F: tools and alternatives | T046–T051; T076–T081; T092 | Needs typed execution contracts and relevant task data; can proceed independently of large-model training |
| G: high-risk designs | T082–T087; D015–D016 | Run bounded prototypes first; reject unbounded state or table growth before full training |
| H: whole-system tradeoffs | D005, D007–D008, D020; T094–T095 | Requires integrated candidates; repeat only the component studies materially affected by integration |
| I: real-device verification | T096 | Requires device availability and a complete emulator-verified bundle |

D007 and D016 can also start early on the host integer model. D005 can start before the calculator port if its recurrent/reset semantics are defined. D008's full timings require integration; do not relabel a sum of microbenchmarks as a measured full request.

### 27.2 How much to run

- Run a smoke test for every new runner before a sweep. A crash, inconsistent scorer, or changed test data invalidates the comparison.
- For a broad first architecture screen, begin with 12–24 feasible configurations, then three seeds on 3–5 finalists. This is a starting allocation, not a cap on experiments.
- For a large grid, use coarse-to-fine exploration. Preserve losing-arm results so later changes can explain when an old approach becomes relevant again.
- For interaction tests, compare baseline, A, B, and A+B using the same examples and seeds. Do not infer combined gains by adding individual speedups or accuracy changes.
- If a method cannot fit even with minimal credible metadata and scratch space, record that bound and stop that implementation. Keep the conceptual idea available if later compression changes the bound.
- If a kernel is exact but slower, keep its result as a negative finding; do not spend training compute solely to justify it unless it offers another measured benefit.
- Before a costly full retrain, provide the owner the measured throughput, proposed steps/tokens, expected disk/memory demand, and the question it will resolve. Ask about genuinely unresolved scope/resource choices; no need for repeated approval of already authorized routine experiments.

### 27.3 Per-experiment output package

Use a new output directory per experiment/arm/seed; never overwrite the existing E048 or X-series evidence. Keep large data, checkpoints, and generated binaries outside versioned documentation.

```text
experiment directory/
  hypothesis.md          question, arms, falsifying result, primary metric
  config.json            revision, seed, model/tokenizer/data hashes, formats
  readiness.md           existing components, modifications, exact runnable command
  environment.json       toolchain/dependencies, host and measurement domain
  training.json          steps, tokens, wall time, memory; omitted if no training
  predictions.jsonl      per-example results; local/private where appropriate
  metrics.json           aggregate and per-task quality with uncertainty
  resource_budget.json   code/weights/tables/sectors/RAM/stack, measured or estimated
  timing.csv             phase, cold/warm mode, repetitions, raw timings, units
  failures.jsonl         representative failures and paired regressions
  conclusions.md         supported finding, rejected hypothesis, next decision
```

Every time/cycle number must state its domain and unit. Every unimplemented cost is an estimate. A host cache simulation is a simulation, not CEmu timing. Approximate arithmetic reports error bounds; exact arithmetic reports byte-for-byte agreement with its integer reference. Whole-system changes report user-task results in addition to neural loss.

### 27.4 What to send back so new ideas can be developed

For completed batches, the most informative handoff is: the experiment directories, a compact table of the nondominated candidates, paired examples newly fixed and newly broken, the top measured runtime costs, and the remaining RAM/archive budget. Also preserve surprising failures and approaches that almost worked. Those can suggest entirely new representations or hybrid systems rather than another small hyperparameter adjustment.

The owner's physical calculator availability is not required for host discovery or CEmu microbenchmarks. If a good direction becomes blocked by hardware access, storage assumptions, a large compute commitment, or a substantial change in supported tasks, ask the owner with the concrete alternatives and current evidence. No such unanswered owner choice blocks documenting this checklist.


---

## 28. Third expansion (2026-11-17): basis

Added 2026-11-17. Sections 28 to 37 add candidates **I161 to I232** and experiment requests **N01 to N24**. They do not repeat I001 to I160, and they leave out every view, lens, scene and diagnostic already in `FFN_OBSERVATORY_VIEW_IDEAS.md` and `FFN_OBSERVATORY_GRAPH_CATALOG.md`. Where an item builds on one of those diagnostics (for example catalog experiment X2), the diagnostic stays there and only the deployed change is listed here. Tags follow section 5.3: **A** adaptation, **S** speculative, **R0/R1/R2** no training, fine-tuning, retraining. Numbers marked *(arithmetic)* are my own calculations and are not measured.

### 28.1 What changed since sections 5 to 27

1. The Category 1 and 2 campaign ran 51 of the experiments (`experiments/category12/cat12_20261114_110715_1d28eb43`). Section 28.2 says which of its results carry information.
2. New hardware research (section 28.3) shows that every archive-read and table-lookup timing in the repository was taken under the **old parallel-flash timing model**, while the owner's TI-84 Plus CE Python has the newer serial flash with a cache. This changes several kernel and layout decisions.
3. Inspection of the existing MLT kernel shows the matmul is limited by instruction fetch, not by the multiply (section 28.3, item 4).

### 28.2 Reading the Category 1 and 2 campaign

All 51 summaries say "supported". In several, the summary contradicts its own table. The rule from the unified plan (F109 claim checker: every number in a write-up must trace to a results file, and every verdict must follow from the pre-registered criterion) should gate these summaries before any of them steers work.

| Result | What the table actually shows | Use below |
|---|---|---|
| Baseline reproduction | 107/133, bit-exact against E048 on all 133 rows | Solid. All new runtime ideas compare against it |
| D002 number renaming (n = 24) | Answer accuracy 33% canonical, 17% same-length digits, 8% different-length digits. The summary's "reliably extracts new operands" is not what the table says | Operand binding is fragile: I191 to I196, I203, I211 |
| D003 wording x composition (n = 16 per cell) | Single-step: 31% familiar wording vs 6% new wording. Multi-step: 0% in both; failures collapse to one step | Wording, not only digits, is a large gap: I191 to I195 |
| D014 constraint audit | 22 of 132 gold expressions unreachable under the deployed constraint, mostly missing constants (4, 8, 52) | I200 |
| D015 search K = 2, 4 | 0 gains, 4 regressions, accuracy 85% to 65%. The summary still recommends K = 2 | Search needs a real verifier first: I201 |
| D011 cheap features | Shallow tree predicts task at 87% held-out | I196, I222 |
| T007, T009, T019 shape and expert screens | Every arm ends at bot-token loss 6.6 to 6.7. Uniform guessing over 1,024 tokens is ln 1024 = 6.93. Arithmetic 0% to 6.7%. These students barely trained, so the "deep/narrow winner", the [2,2,4,4] allocation and the deployment recommendation are untested, not supported. The recommendation's "width 128 (residual dim 768)" is also internally inconsistent | Rerun with a fair budget: N21. Motivates I210 |
| T043 coverage and extrapolation | Extrapolation 0% in all arms. Factorial coverage cut seen-length accuracy from 42% to 12%. Summary: "dramatically increases ... from 6.7% to 6.7%" | No evidence for I111/I112 yet |
| T044 hard language | Gains from 0% to 8% to 17% on very small sets | Directional only |
| T045 explanation targets | Answer-only 72.5%, minimal explanation 60%, long rationale 10% | Real signal at this size: keep replies answer-first |
| T061 KV formats | Copy accuracy 100% even at 2-bit keys, so the test cannot tell formats apart. RAM numbers are arithmetic | Needs a harder copy test |
| T046 to T051 numeric services | C components pass 14/14 tests in CEmu | Real, small test sets |
| T070 sector packing | A 37-sector bundle installs in CEmu | Real and useful |
| T074 table lookup | 376.4 cycles per flash lookup vs 1,839.4 for interpolation in CEmu | Measured under parallel-flash timing, see 28.3 |
| D016 error carry | Removes lost recurrent updates on synthetic streams | Supports I087 |

### 28.3 Hardware facts the plan has not used

Sources: a Cemetech hardware write-up, the documentation of a third-party CE emulator, a Cemetech wait-state thread, and the CEmu source in `third_party/CEmu`. The first three are secondary sources. None of these numbers is measured on the owner's calculator.

1. **Two flash generations.** CE units before 2019 use parallel flash with about 9 to 10 cycles per byte read. The 2019 revision (revision M and later, and the Python editions) uses serial QSPI flash behind a cache: 2-way set-associative, 128 sets, 32-byte lines (8 KB in total), about 2 to 3 cycles on a hit and about 197 cycles on a miss. Wait-state changer programs have no effect on revision M and Python units because of this chip change.
2. **RAM has wait states too.** Every RAM read costs three wait states and every write one (about 4 and 2 cycles). Programs run from RAM, so **every opcode byte fetched costs about 4 cycles**.
3. **The repository's CEmu runs use the old flash model.** In `third_party/CEmu/core/asic.c`, `asic.serFlash = (asic.revision >= ASIC_REV_M)`. The headless runner's `gui_handle_reset` returns "auto", so CEmu picks the revision from the boot code. The stand-in ROM reports boot code 5.1.5 and `revision=2` (revision I) in FACTS.md, which means parallel flash with `flash.ports[0x05] + 6` wait states. So E003's "+5 cycles per archived byte", E004's +0.85% and T074's 376-cycle lookup are parallel-flash numbers. On the owner's CE Python, sequential streaming costs roughly 197 / 32, about 6 cycles per byte *(arithmetic, line misses only)*, and a scattered read into a large flash table can cost about 197 cycles. Small hot data that stays in the 8 KB cache costs 2 to 3 cycles, which is less than RAM.
4. **The matmul is fetch-bound.** The MNIST MLT inner loop (`calc/infer_mnist_int8_mlp/asm/dot_row_mlt.s`) is 23 bytes of code per multiply-accumulate (`ld b,(ix+0)` 3, `ld c,(iy+0)` 3, `mlt bc` 2, `ld hl,0` 4 in ADL mode, `ld l,c` 1, `ld h,b` 1, `add hl,de` 1, `ex de,hl` 1, `inc ix` 2, `inc iy` 2, `dec a` 1, `jr nz` 2). At about 4 cycles per fetched byte that is about 92 cycles of fetch per MAC *(arithmetic)*. The measured total is 2,961,364 cycles for 21,120 MACs, about 140 cycles per MAC including per-row overhead (E006). Most of the time is fetching instructions.
5. **CEmu models LCD DMA** (`emu_set_lcd_dma`, `lcd.useDma`). In 16-bit color the LCD controller reads the 153,600-byte frame buffer from RAM on every refresh, on the same bus the CPU uses.

---

## 29. Platform speed from the hardware facts (I161 to I176)

- **I161: Retarget timing and the cost model to serial flash [A/R0].** Force ASIC revision M in headless CEmu (N01), rerun E002, E003, E004, E035 and T074, and refit `compiler/estimate_kernel_cycles.py` with a per-line cache model (hit cost, miss cost, 2-way LRU). Until then, label every archive-related cycle number "parallel-flash timing". Obstacle: boot code 5.1.5 may not run on emulated revision M hardware. A ROM dumped from the owner's own calculator would remove that doubt once it is available.
- **I162: Instruction-byte budget for every inner loop [A/R0].** Optimize bytes fetched, not instruction count. Sketch, not assembled: weights through `HL`, activations through `DE`, accumulator in `IX`: `ld b,(hl)` / `inc hl` / `ld a,(de)` / `ld c,a` / `inc de` / `mlt bc` / `add ix,bc`, about 9 bytes per MAC, unrolled 8 times so loop control is amortized. Against 23 bytes today, that is roughly 2x on the matmul *(arithmetic, unmeasured)*. Avoid `(ix+d)` addressing and `ld hl,0` (4 bytes in ADL mode). Signed weights still need the zero-point or sign handling of I099 or I175.
- **I163: Run the innermost loop from the flash cache [S/R0].** On serial flash a cache hit (2 to 3 cycles) is cheaper than a RAM fetch (about 4). A 100 to 300-byte unrolled kernel executing from flash could fetch faster than from RAM, as long as the weight stream does not evict it. The loop is re-touched every iteration, so LRU keeps it as the most recent way in its sets. Open questions: whether code may run from an archived AppVar on this OS (Apps do run from flash), and conflict with streamed weights mapping to the same sets. Measure under N01 first.
- **I164: Place data by reuse distance [A/R0].** Anything read more than once per token (activation tables, router, class head, calc-mode rows, tokenizer hot nodes) goes to RAM or to a small flash region that stays cached. Anything read once per token (large matrices) streams sequentially from flash. Scattered reads into large flash tables are the worst case on serial flash. Re-check T074's verdict under N01.
- **I165: Align and pad every weight block to 32-byte lines, scales beside their weights [A/R0].** A block starting mid-line pays an extra miss. Pad rows, columns, groups and scale records to line boundaries and store each group's scale inside the same line as its weights, so one miss brings both. The sector packer must count the padding.
- **I166: Line-major batched prompt ingestion [S/R0].** A refinement of I109 for the cache. For B buffered prompt tokens, apply each 32-byte weight line to all B inputs before moving on, so one miss serves B tokens. This works for minGRU gate and candidate projections and expert up-projections, whose inputs do not depend on recurrent state at that layer. RAM cost: B input vectors and B output accumulators.
- **I167: Measure and pause LCD DMA during compute [S/R0].** Time a token with the LCD in 16bpp, 8bpp, 1bpp and with the controller paused between screen updates (CEmu models the DMA). Whether the panel keeps showing the last frame while the controller is paused must be checked on the device.
- **I168: Interrupts off for a whole token [A/R0].** Measure the OS interrupt handler's share of cycles during inference, disable interrupts for the duration of one token, and poll the keypad between tokens (I135). This is broader than the EXX safety note in the plan.
- **I169: Measure every reachable memory region [S/R0].** Data reads and code fetch from RAM, VRAM, the LCD cursor-image RAM (1 KB), palette RAM and a flash cache hit. If any small region has fewer wait states, put the hottest table or the kernel there. Unverified hypothesis, cheap to check.
- **I170: Self-modifying code for per-call constants [A/R0].** Code runs from RAM, so shift counts, row lengths and pointers can be patched into the instruction stream before a matrix call. That frees registers for more unrolled accumulators and removes per-iteration loads.
- **I171: Weights compiled to code for small hot matrices [S/R0].** Turn the router (4 x 256), finish head and calc-mode head (I184) into straight-line add/subtract code with zero weights omitted. Code size is time here (about 4 cycles per fetched byte from RAM, less from cache under I163), so only small matrices qualify. The router at about 1,024 weights is about 2 to 3 KB *(arithmetic)*. Compare against the MLT kernel per weight.
- **I172: Two accumulators in one 24-bit register [S/R0].** When a kernel only adds (ternary weights, binary activations, lookup partial sums), pack two 12-bit lanes in one 24-bit register and add both with one `ADD`. A signed 12-bit lane holds plus or minus 2,047, so at most 16 additions of values up to 127 before splitting *(arithmetic)*. Carries between lanes must be impossible or corrected with a bias.
- **I173: Binary-activation down-projection [S/R1].** The Observatory run found nearly every firing neuron sitting at code 255. If that holds corpus-wide (catalog X1, X2), the down-projection is 255 times the sum of the 32 selected weight columns, plus a correction for the few unsaturated codes. That is column additions with no multiplies. Fine-tune with codes forced to 255 so no correction is needed and the kernel is exact. The diagnostic is in the catalog. This item is the deployed kernel plus the fine-tune.
- **I174: Predict the top-32 before the up-projection [A/R1].** Each layer computes a dense 256 x 256 up-projection, then keeps 32 outputs. Train a cheap predictor (low-rank 256 to 16 to 256, or a sign sketch, or SLIDE-style hashing) that proposes about 48 candidates, compute only those rows exactly, then take the exact top-32 among them. 48 of 256 rows is 19% of the up-projection MACs *(arithmetic)*. Train with the predictor in the loop so the deployed selection is the trained one. Deja Vu and PowerInfer motivate predictor-based activation sparsity in large models. Whether a predictor is accurate enough at width 256 is unknown.
- **I175: Sign-sorted row layout [A/R0].** Store each row's nonzero weights grouped by sign as unsigned magnitudes. The inner loop does unsigned MLT into one accumulator for the positive group and another for the negative group, then subtracts once. No per-weight sign work. Compare against I099 zero-point hoisting.
- **I176: Quarter-square multiply, as a falsifier [S/R0].** x*y = floor((x+y)^2 / 4) - floor((x-y)^2 / 4) with a 511-entry table of 16-bit squares (about 1 KB). Probably slower than MLT, but it multiplies 9-bit pre-added sums directly. Listed so it is tested once and not rediscovered.

## 30. FFN, routing and layer designs that cut compute or storage (I177 to I190)

- **I177: Zero-computation experts [A/R2].** Add a zero expert, a copy (skip) expert and a constant-vector expert to each router (MoE++). Easy tokens such as punctuation and `</calc>` take the free path. Router cost grows by three outputs, and a free expert costs nothing. MoE++ reports 1.1x to 2.1x expert throughput on large models. Train with a usage target so the free experts are actually chosen.
- **I178: Per-token k [S/R2].** The router also chooses k from {8, 16, 32}. Down-projection cost scales with k, and up-projection cost does too when combined with I174. E038d showed k is baked in at inference, so this must be trained with variable k.
- **I179: Hash routing [A/R2].** Route by a fixed hash of the token id (Hash Layers). No router weights, deterministic, and the expert is known the moment the token is, so per-expert setup can happen during the previous token's tail. The paper reports results competitive with learned routing and no balancing loss.
- **I180: Product-key memory instead of some expert FFNs [A/R2].** Two sets of 16 half-keys (dimension 128) address 256 slots; score 32 half-keys, take the top-k slots, read k value rows from flash. Example *(arithmetic)*: 4,096 value rows x 256 INT4 is 512 KB of capacity in flash, with only about 4K MACs of scoring per token plus k row reads. Capacity sits in flash and compute stays small, which suits this device.
- **I181: Hashed n-gram memory [S/R2].** A table indexed by a hash of the last two or three token ids, added to the residual at one layer. Zero MACs and one 128 to 256-byte read per token. E032's per-layer embeddings (keyed by the current token only) gave a non-significant -0.78%. N-gram keys carry context the token alone does not. Collision rate is set by table size.
- **I182: Factorized embedding [A/R2].** The 1,024 x 256 INT8 embedding is 262,144 bytes (4 sectors). Factored as 1,024 x 64 plus 64 x 256 it is 81,920 bytes *(arithmetic)*, freeing about 2.75 sectors, for one 64 x 256 product per token. Alternative: INT4 embedding rows.
- **I183: Structured mixing instead of some dense projections [S/R2].** Diagonal x Walsh-Hadamard x diagonal (ACDC, Fastfood) or Monarch factors. A 256-point fast Walsh-Hadamard transform is 2,048 additions or subtractions and no multiplies, with 512 stored scales. This differs from E016, where Hadamard was a rotation for quantization (it lost). Here it replaces a learned matrix and must be trained in.
- **I184: Separate calc-mode head [A/R2].** Inside `<calc>` only 18 symbols are legal. A 256 x 18 head trained only on calc positions replaces the class-factored head there (18 rows instead of 64), and the main head no longer models digits.
- **I185: Attention read only where it is needed [S/R2].** Write keys and values for every token, but compute the attention read only inside `<calc>`, right after `</calc>`, and at name positions. Elsewhere the residual passes through. Train the same way. Saves attention compute on prose tokens.
- **I186: Layer skipping for recurrent layers [A/R2].** A per-token, per-layer skip decision (mixture-of-depths). A skipped minGRU holds its state and the residual passes through, so the whole layer's compute is saved. Extends I018's hold gate into an actual compute skip.
- **I187: Seed-generated weights [S/R1].** Store each block as a pseudo-random generator seed plus a few coefficients, as in SeedLM, which reports 3 to 4-bit compression. The eZ80 generates the basis with shifts and XOR. This trades flash for compute, and compute is the scarce resource here, so try it only for cold capacity (rare experts, a story pack) where flash is the binding limit.
- **I188: Fixed random recurrent features [S/R2].** One recurrent layer whose weights are regenerated from a seed (zero storage), with only gates and readout trained, in the reservoir style. Probably weak for language, but a quick falsifier at width 256.
- **I189: Logic-gate or Tsetlin classifiers for small decisions [S/R2].** Router, finish head, intent and operator prior as differentiable logic-gate networks or Tsetlin machines: bitwise AND, OR and XOR on 8-bit registers, no multiplies. ECLIPSE already trained a logic-gate network for MNIST (95.35%). Compare with T077's 91-byte tree.
- **I190: Firing-rate floor in training, then per-bank width [A/R2].** Penalize neurons whose selection rate falls below a floor, then remove never-selected neurons and let each bank keep its own width. The pruning idea itself is in `FFN_OBSERVATORY_IMPROVEMENTS.md` 3.2. This adds the training floor and variable width.

## 31. Reading the prompt better, aimed at operator and direction errors (I191 to I202)

About 15 of the 26 remaining selection failures in the shipped mode are wrong operator or direction (results log, 2026-11-12), and D003 shows single-step accuracy falling from 31% to 6% under new wording.

- **I191: Backward prompt encoder [S/R2].** The prompt is complete before generation, so run one extra backward minGRU pass over it and feed its states to the decoder. In "how many feet are in 96 inches", a causal model reads "feet" before it knows the number's unit, and in "convert 96 inches to feet" it reads the number before the target. Cost: one extra single-layer pass over the prompt only.
- **I192: Read the prompt twice [S/R1].** Feed the prompt, a separator, and the prompt again. On the second read the state already holds the whole question (the "echo" idea from embedding work). Cost: twice the prompt ingestion. Training-format change only.
- **I193: Target clause first [S/R1].** A deterministic front end moves the target clause ("to feet", "in feet", "per hour") ahead of the numbers, and training uses the same order. No runtime model cost.
- **I194: Canonical operator and unit words [A/R1].** Extend D004's numeric normalizer (100% equivalence) to operator words and unit synonyms: "times", "multiplied by", "x" become `*`; "ft", "foot", "feet" become one form. The model sees fewer phrasings. Keep the original text for display.
- **I195: Spoken-arithmetic transcriber [A/R0].** A rule-based parser for prompts that are arithmetic written in words ("three hundred fifty one plus 905") emits the expression directly and skips the model. This extends I131 from symbol input to word input. Precedence prompts (1 of 15 correct before E048) benefit most, because word order is expression order.
- **I196: Front-end operator prior as a logit bias [S/R1].** The shallow tree (D011, 87% held-out) predicts the operator and direction. Add its prediction as a bias on operator logits inside `<calc>`, with the strength tuned on fresh rows. If the tree and the model disagree strongly, ask with soft keys (I137) instead of guessing.
- **I197: Deployed operator head at the end of the prompt [S/R2].** A small head reads the prompt-end state once and picks the operator and direction before the expression starts. Decoding is then constrained to it. Unlike I059 the head ships. Compare with I196.
- **I198: Pause tokens before the operator [S/R2].** Train with one or two `<pause>` tokens after the first operand, so the recurrent state gets extra steps before committing to an operator. Cost: one or two model steps per expression.
- **I199: Minimal-pair margin loss [S/R1].** For prompt pairs that differ only in direction ("A per B", "B per A"), add a hinge loss requiring the operator logit difference to flip sign between the two. T044 tested pairs as data. This tests them as a loss.
- **I200: Context-gated unit constants [A/R0].** D014: 22 of 132 gold expressions are unreachable because constants such as 4, 8 and 52 are missing. Mine every constant used in training `<calc>` expressions together with the unit words of its prompt, and allow a constant only when its unit words are present (12 only with inches or feet, 52 only with weeks). Also adopt the results-log fix: prefer extending a typed number over closing on a constant (`8*3` instead of `8*32`).
- **I201: Learned verifier head [S/R2].** A tiny classifier on (prompt-end state, candidate expression state), trained on evaluator labels, accepts or rejects. When it rejects and the operator margin is low, try the second operator once. D015's search lost because candidates were checked only for syntax and binding, so the verifier is the missing piece. Count its extra pass.
- **I202: Paraphrase agreement check [S/R0].** Run the model on the raw prompt and on the canonical prompt (I194). If the expressions agree, answer. If not, ask (I137). This is a disagreement detector, not candidate search.

## 32. Fewer generation steps without changing answers (I203 to I209)

- **I203: Skip forced steps [A/R0].** When the constraint leaves exactly one legal token, skip the output head for that step. Once the digits written so far match exactly one allowed number, emit its remaining digits without head evaluation. State ingestion still runs for every emitted token.
- **I204: Cheap ingestion of the model's own tokens [S/R2].** Train a light update path (embedding plus one layer) for tokens the model just emitted with a high margin, and use full ingestion for user tokens and low-margin tokens. I did not find this exact scheme. Risk: state drift, so train with the mixed path in the loop.
- **I205: Multi-token heads for fixed stretches [S/R2].** Extra heads predict the next two to four tokens, and their output is accepted without verification only in deterministic stretches (`</calc>`, injected result, `.`, `<end>`). The runtime grammar decides acceptance, unlike Medusa-style verification. Pair with I204 so accepted tokens are ingested cheaply.
- **I206: Remove segment-boundary `▁` tokens from the training format [A/R2].** Training encodes each segment separately, so `▁` (929) appears after `</calc>`, before `.` and before `<end>` (DISCOVERIES 4.6), and each one costs a generated step from the 45-token budget. Retrain with whole-string encoding and inject results without 929. E048 kept 929 to match today's format. This changes the format instead.
- **I207: Superword tokens for frequent phrases [A/R2].** A SuperBPE-style second stage that merges across spaces. The paper reports up to 33% fewer tokens at a 200K vocabulary. The effect at 1,024 pieces is unknown. Needs a tokenizer retrain, new embeddings, exporter and goldens.
- **I208: Exact-prompt reply cache [A/R0].** An archive table of verified replies for the most frequent normalized prompts (after I194). Unlike I123 it stores whole replies for exact matches. Tiny, and instant on a hit.
- **I209: Precompute the answer while the user types [S/R0].** With autocomplete predicting the rest of the prompt, compute the reply for the top completion during idle keypad time, so ENTER on the predicted prompt shows the answer at once. Extends I134. It must never delay key handling.

## 33. Training and optimization (I210 to I220)

- **I210: Unlimited verified data and a training-length ladder [A/R1].** The generator and evaluator can produce unlimited correct rows, yet E036 trained 1,500 iterations on 2,657 rows. Train at 1x, 4x, 16x and 64x the steps with fresh rows in every batch, and select checkpoints on the probe split. Every small arm in T007 and T019 stopped near uniform loss, which is evidence that the budget, not the shape, limited them. Possibly the cheapest large gain in this list.
- **I211: Copy pretraining stage [A/R1].** Before chat, train on a synthetic task that copies random 1 to 7-digit strings from the prompt into `<calc>`, then keep it in the mix at a low rate. It targets the length cliff (the probe baseline was 0 correct at 4 to 6 digits).
- **I212: Train with the decode constraint inside the loss [S/R1].** At `<calc>` positions, normalize the softmax over only the tokens the runtime would allow. Training then matches decoding, and capacity is not spent suppressing impossible tokens.
- **I213: Evolution strategies on the exact integer model [S/R1].** Perturb weights with seeded noise, score each population member by exact shipped-mode accuracy (packed INT4, constraint on), and move toward the reward-weighted noise. There is no straight-through mismatch, and the reward is the shipped metric itself. A 2025 paper reports evolution strategies fine-tuning all parameters of billion-parameter LLMs; this model has 4.4M. Score on fresh rows each generation.
- **I214: Discrete search on integer codes [S/R1].** Greedy or annealed flips of individual INT4 codes in the rows most implicated in wrong tokens, accepted only if accuracy on fresh rows improves, with a random-row control. Unlike the closed E038 and E039 direction edits, this is search, not a single direction. Overfitting risk is high, so use new rows every round.
- **I215: Learned rounding when packing to INT4 [A/R1].** AdaRound-style per-weight up or down choices, or GPTQ-style error compensation, when converting INT8 to grouped INT4. The 21 rows that flip between INT8 and packed INT4 show rounding matters. Post-training and cheap.
- **I216: Select on the packed deployed format [A/R0].** Run checkpoint and seed selection on the packed INT4 shipped decode, not on INT8, since the two disagree on 21 of 133 rows.
- **I217: Recursive refinement for the expression [S/R2].** A tiny two-layer network updates a latent state and an answer state for n steps with deep supervision, reusing the same weights at every step (TRM: 45% on ARC-AGI-1 with 7M parameters). Apply it to a fixed set of expression slots (operator plus operand pointers), not free text. Storage stays small and compute grows with the step count.
- **I218: Looped block for longer operands [S/R2].** One shared block applied a number of times that grows with operand length. Looped transformers improved arithmetic length generalization. The recurrent analogue is extra internal steps per digit.
- **I219: Abacus-style digit-position features [A/R2].** Each digit token gets an embedding of its index within its own number, as in Abacus embeddings, which directly helps copy alignment. Overlaps I032. This is the specific published recipe to try first.
- **I220: Within-session learning on the calculator [S/R0].** When the user corrects an answer ("no, divide"), apply a perceptron-style integer update to an operator-bias vector or the finish head (about 256 bytes of RAM) for the rest of the session. Nothing persists, in line with the owner's no-memory decision. Test on simulated correction sequences first.

## 34. Hybrid and system designs (I221 to I226)

- **I221: Transcribe, then compile [S/R1].** The model rewrites the question into a small canonical language (for example `convert 96 in ft`, `add 351 905`), and a deterministic compiler turns that into the expression. The model's output space is small and fully checkable. Compare with writing `<calc>` directly.
- **I222: Clarify on disagreement [S/R0].** If any two of {tree prior, model, paraphrase run} disagree on the operator, ask with soft keys. Otherwise answer. Measure interruptions against wrong answers avoided.
- **I223: Route-signature novelty flag [S/R1].** Ship a bitset of the six-expert route signatures seen at operator positions in training (4,096 bits, 512 bytes). An unseen signature marks the answer low-confidence or triggers I222. The observatory shows route signatures. This uses them at runtime.
- **I224: Show the margin [A/R0].** A small on-screen marker for low operator margin, so the user knows when to double-check. UI only.
- **I225: Math and chat as low-rank deltas on one backbone [A/R2].** Restore general chat (1.38 to 3.78 nats after the arithmetic pivot) by training a chat backbone and storing math as low-rank deltas (rank 8 per matrix is a few KB), selected by the intent tree. This matches the owner's interest in LoRA-style specialists.
- **I226: Merge the chat and math checkpoints [A/R1].** Task arithmetic or TIES merging of the pre-pivot chat student and the arithmetic student, then check that both abilities survive. E043 soups average within one task. This merges across tasks.

## 35. Exact micro-optimizations and numerics (I227 to I232)

- **I227: Square only the winners [A/R0].** ReLU squared is strictly increasing for positive inputs, so top-32 on the pre-activation `h` gives the same set as top-32 on `relu(h)^2`. Square only the 32 winners instead of all 256, keeping the lowest-index tie rule for zeros. Verify against the integer reference, since S3-T20 already selects before saturation.
- **I228: Bound-based early abort in the up-projection [S/R0].** Compute each row's dot product in chunks and keep the current 32nd-best value. Abort a row when its partial sum plus the largest possible remaining contribution (precomputed per row from weight magnitudes and the activation bound) cannot beat it. Exact. The savings depend on how tight the bound is. Complements I174.
- **I229: Start every conversation from a stored state [A/R0].** Every conversation begins with the same tokens (`<user>`, style tag). Store the recurrent state after that fixed prefix and start from it. Exact, and it saves those passes on every turn's start.
- **I230: Block exponent for the residual [S/R1].** One power-of-two exponent per residual vector per token with INT8 mantissas, instead of 24-bit values throughout. Keeps range with less memory traffic. Must be trained in or proven against the S3-T20 residual contract.
- **I231: Drop function words before ingestion [S/R1].** A deterministic filter removes words that carry no task information before the model reads them, and training uses the same filter. Fewer prompt tokens to ingest. Direction words ("to", "in", "per") must be kept.
- **I232: Style token hard-routes one layer [S/R2].** Let `<ste>` and `<normal>` force the expert choice in one layer, so style capacity is kept apart from math capacity.

---

## 36. Experiments requested from the owner (N01 to N24)

These follow the shared contract in section 25.2. Fresh rows, never the 150-row eval. "Needs code" means a runner must be written and smoke-tested before the owner runs it; no command below is invented.

### 36.1 First wave: cheap, and each one changes what the rest of the list is worth

| # | Experiment | Tests | Needs code | Send back | Decides |
|---|---|---|---|---|---|
| N01 | Force ASIC revision M in headless CEmu, rerun E002, E003, E004, E035 (MLT arm) and T074, each with LCD DMA on and off | I161, I164, I167, I169 | Small patch: `gui_handle_reset` in `third_party/CEmu/tests/autotester/headless_cli.cpp` returns `loaded_rev`; make it return revision 3 when an environment variable is set, and confirm `status` reports `revision=3`. May fail if boot code 5.1.5 refuses revision M | `results.csv` per benchmark under both revisions, and the `status` line | Whether every kernel and layout choice so far needs re-ranking |
| N02 | Rewrite the MLT inner loop to the byte budget of I162, time one 256 x 256 layer under revisions I and M | I162, I163, I170, I175 | eZ80 assembly (agent can write it) | Cycles per layer, bit-exact check | Size of the kernel headroom |
| N03 | Catalog X1 (share at code 255 over the 133 rows) and X2 (force nonzero codes to 255) | Precondition for I173 | Catalog defines them | Share, accuracy delta | Whether the add-only down-projection is exact enough |
| N04 | Count forced steps and unique-prefix digits in the E048 per-row traces | I203 | Offline script over existing records | Share of model steps skippable | Value of I203 |
| N05 | Count segment-boundary 929 tokens per reply in training data and E048 outputs | I206 | Offline script | Tokens per reply | Value of I206 |
| N06 | Mine unit constants and gate them by context, rerun selection in shipped mode | I200 | Runtime change plus mining script | Paired b/c vs 107/133 | Ship or drop |
| N07 | Tree prior as an operator logit bias, three strengths | I196, I222 | Runtime change, tree from D011/T077 | Paired b/c, disagreement rate | Ship or drop |

### 36.2 Second wave: training arms (one change each, from S3-T19b, paired gate)

| # | Experiment | Tests |
|---|---|---|
| N08 | Training-length ladder 1x, 4x, 16x with fresh generated rows per batch | I210 |
| N09 | Copy pretraining stage, then the normal fine-tune | I211 |
| N10 | Constraint-normalized loss at `<calc>` positions | I212 |
| N11 | Prompt read twice; backward prompt encoder (two separate arms) | I192, I191 |
| N12 | Target-clause-first reordering; operator and unit canonicalization (two arms) | I193, I194 |
| N13 | Pause tokens before the operator | I198 |
| N14 | Minimal-pair margin loss | I199 |
| N15 | Learned rounding for INT4 packing, and selection on packed format | I215, I216 |
| N16 | Evolution strategies pilot: population 16 to 32, about 20 generations, fresh rows each generation | I213 |
| N17 | Verifier head trained offline on E048 right and wrong outputs; report AUROC on fresh rows before any decode use | I201 |

### 36.3 Third wave: architecture arms (retraining, host first, CEmu only for finalists)

| # | Experiment | Tests |
|---|---|---|
| N18 | Zero-computation experts; per-token k (separate arms) | I177, I178 |
| N19 | Offline: on captured up-projection inputs, how often a rank-16 predictor's top-48 contains the true top-32 | I174 (gate before any training) |
| N20 | Product-key memory replacing one layer's experts | I180 |
| N21 | Rerun the T007/T019 shape and expert screens trained to a loss plateau, not a fixed tiny budget | Corrects 28.2 |
| N22 | Factorized embedding at equal steps | I182 |
| N23 | Merge chat and math checkpoints (task arithmetic, TIES) | I226 |
| N24 | Hash routing vs learned top-1 | I179 |

### 36.4 Why this order

N01 comes first because it can change the ranking of every kernel and layout item, and it is a small patch. N03 to N07 are offline counts or runtime-only changes that either ship directly or tell whether an item is worth any effort. N08 is first among the training arms because the T007/T019 losses suggest the training budget may be the main limit, which would change how every other training arm should be run. The rest stay open. Nothing here is rejected by being later in the order.

## 37. Sources for sections 28 to 36

Fetched or searched on 2026-11-17:

| Source | Used for |
|---|---|
| [Cemetech: TI Education, a world leader in bad semiconductor design](https://www.cemetech.net/forum/viewtopic.php?p=286130) | RAM wait states, parallel vs serial flash, cache line size, miss cost (28.3) |
| [Third-party CE emulator memory map](https://www.mintlify.com/hunterchen7/ti84ce/concepts/memory-map) | Serial flash cache geometry and hit/miss cycles (28.3) |
| [Cemetech: advanced wait-state changer](https://cemetech.net/forum/viewtopic.php?p=269873) | Revision M and Python editions have the new flash chip (28.3) |
| `third_party/CEmu/core/asic.c`, `flash.c`, `lcd.c`, `tests/autotester/headless_cli.cpp` (local) | Revision selection, flash wait states, LCD DMA (28.3, N01) |
| [Less is More: Recursive Reasoning with Tiny Networks (TRM)](https://arxiv.org/abs/2510.04871) | I217 |
| [SeedLM](https://arxiv.org/abs/2410.10714) | I187 |
| [MoE++: zero-computation experts](https://arxiv.org/abs/2410.07348) | I177 |
| [Hash Layers for Large Sparse Models](https://arxiv.org/abs/2106.04426) | I179 |
| [Evolution Strategies at Scale](https://arxiv.org/abs/2509.24372) | I213 |
| [SuperBPE](https://arxiv.org/abs/2503.13423) | I207 |

Cited from prior knowledge, identifiers not re-fetched in this pass (check before quoting numbers): Deja Vu (arXiv 2310.17157), PowerInfer (2312.12456), SLIDE (1903.03129) for I174; Large Memory Layers with Product Keys (1907.05242) and Memory Layers at Scale (2412.09764) for I180; ACDC (1511.05946), Fastfood (1408.3060), Monarch (2204.00595) for I183; Differentiable Logic Gate Networks (2210.08277) and the Tsetlin Machine (1804.01508) for I189; Mixture-of-Depths (2404.02258) for I186; pause tokens (2310.02226) for I198; echo embeddings (2402.15449) for I192; multi-token prediction (2404.19737) and Medusa (2401.10774) for I205; AdaRound (2004.10568) and GPTQ (2210.17323) for I215; looped transformers for length generalization (2409.15647) for I218; Abacus embeddings (2405.17399) for I219; task arithmetic (2212.04089) and TIES merging (2306.01708) for I226; data-constrained scaling (2305.16264) and grokking (2201.02177) for I210.
