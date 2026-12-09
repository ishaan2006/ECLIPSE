# ECLIPSE AI & Calculator Runtime: Future Improvements Roadmap

This document covers all proposed improvements for the **ECLIPSE** language model, `<calc>` tool-use library, decode-time self-correction, eZ80 hardware/SRAM optimizations, and TI-84 Plus CE OS integration.

> **Note on Numbers:** Existing repository measurements are labeled with their verification domain (`[host]`, `[host-int]`, `[CEmu-standin-rom]`). All projected speedups, memory savings, and accuracy gains for unbuilt features below are **unmeasured engineering estimates**.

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

## 5. Long-Context & Statistics Word-Problem Compression (`Extract -> Solve`)

### 5.1 Two-Pass Structured Parameter Extraction for Long Prompts (>128 Tokens)
- **Motivation:** Statistics and multi-sentence word problems often span 150–300+ tokens of narrative boilerplate around 4–6 key numbers ($n=50, \bar{x}=800, s=40, \alpha=0.05$), exceeding the 128-token context window (`CONTEXT_TOKEN_CAP = 128`).
- **Pass 1 (Chunked Grammar-Constrained Extractor):**
  - Feed the long problem in $\le 100$-token chunks and train the model to emit a compact structured summary of givens and target, e.g.:
    `<vars>n=50;mean=800;sd=40;cl=0.95;find=ci_mean</vars>` (~15–20 tokens).
  - Enforce a decode constraint + copy-gate rule (extending [`ToolSpanConstraint`](../reference/stage3_tool_constraint.py)) so Pass 1 can **only emit number literals that appeared in the source prompt**, preventing dropped or hallucinated values during compression.
- **Pass 2 (Solver Pass on Compressed Context):**
  - Discard the raw narrative from the context window and run the solver on just the ~20-token `<vars>...</vars>` state, leaving 100+ tokens of context budget for `<calc>...</calc>`, injected results, and the final interpretation.

### 5.2 Streaming Recurrent State Across Chunks (`minGRU` State Carry-Over)
- **Concept:** Because 5 of the 6 layers in [`IntegerStage3Model`](../reference/stage3_integer_model.py) (`mingru, mingru, mingru, attn, mingru, mingru`) are recurrent `minGRU` layers with a fixed 256-element state vector ($O(1)$ memory regardless of sequence length), long prompts can stream through the 5 `minGRU` layers while only keeping extracted `<vars>` tokens and the final question inside Layer 3's 128-token attention KV cache and copy-gate token set.
