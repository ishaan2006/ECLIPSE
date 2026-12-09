# ECLIPSE Stage 3: context file for a new agent

Written 2026-11-12. Owner: Ishaan Dixit. Repository: `~/TIG1` on his Mac (Apple Silicon).

This file is the single place to learn what ECLIPSE is, what is already built, what the next goal is, the plan
to reach it, and the reasons behind each choice. Read it top to bottom once. It is a planning document: nothing
in sections 5 to 9 has been built or measured yet.

**How to treat the numbers here.** Section 3 numbers are measured and come from the repository
(`docs/PROJECT_OVERVIEW.md`, `agent_state/STATE.md`, `agent_state/FACTS.md`). Every speed, size and cost number
in sections 5 to 9 is an estimate made in conversation and must be replaced by a measurement before it is
relied on or published.

---

## 1. What ECLIPSE is

ECLIPSE runs neural networks on an unmodified TI-84 Plus CE Python graphing calculator, with no added hardware.
It covers the whole path: training on a laptop, converting models to integer-only form, a compiler and cost
model, eZ80 assembly kernels, and measured experiments.

### Hardware limits (these shape every decision)

| Limit | Value | Source |
| --- | --- | --- |
| CPU | eZ80 at 48 MHz, no FPU, 8x8 hardware multiply (`MLT`) only | hardware |
| `int` width | 24 bits. 32-bit and 64-bit math are slow library calls | FACTS.md |
| User RAM | about 154 KB (147,563 bytes free with LibLoad libraries installed) | FACTS.md |
| Static data per program | about 61 KB (BSS plus heap window) | FACTS.md |
| Archive flash | 42 usable 64 KB sectors, each AppVar inside one sector, about 2.71 MB free | E026, FACTS.md |
| AppVar size | at most 65,512 bytes | docs/stage2_memory_budget.md |
| Flash vs RAM read cost in CEmu | archive costs +5 cycles per 8-bit access, +15 per 24-bit access | E003 |
| Compiler | clang 19.1 for eZ80 does not emit `MLT`. An 8-bit multiply compiles to a 416-cycle library call | E002 |

The physical calculator runs OS 5.8.5 (per the owner) and needs the arTIfiCE v3 jailbreak to run native
programs. **The calculator is currently not available to the owner**, so all work is done in the CEmu emulator.

---

## 2. Rules of the project

1. **Label every result.** `[host]` laptop, `[host-int]` host integer reference, `[CEmu-standin-rom]` headless
   CEmu on a stand-in ROM (OS 5.3, not a Python edition), `[device]` physical calculator. There are no
   `[device]` results yet, so never claim something "runs on the calculator".
2. **Bit-exact or it does not count.** A calculator program is accepted only when its outputs equal the Python
   integer reference exactly (tokens and logit hashes).
3. **Hypothesis first.** Each experiment commits its hypothesis and kill criterion before the run, and reports
   falsified predictions.
4. **Integer reference before calculator code.** Change the Python integer reference first, then the C or
   assembly.
5. **Git identity.** Commits and PRs go in the owner's name only (Ishaan Dixit, GitHub `ishaan2006`), using the
   repository's configured identity. Do not add "Co-Authored-By", "Claude-Session" or "Generated with" lines.
6. **Never commit** the ROM, TI OS files, toolchain, CEmu sources, datasets or checkpoints (see `.gitignore`).
7. **Credentials stay local.** The OpenAI Codex login and any API keys stay on the Mac, read from the local login or
   environment variables, and are never committed. Anything that spends the owner's plan limits or money runs
   manually, not on a schedule.
8. **Engineering principles** from `ECLIPSE_AGENT.md`: YAGNI, DRY after the second duplication, fail fast,
   simple first, delete aggressively, semantic naming.

### Repository map

| Path | Contents |
| --- | --- |
| `ECLIPSE_AGENT.md` | Master prompt for the autonomous agent (about 1,300 lines). `CLAUDE.md` points to it |
| `agent_state/` | `STATE.md` (current state), `FACTS.md` (measured facts), `DECISIONS.md`, `HUMAN_QUEUE.md`, `TASKS.json`, `LOG.md` |
| `calc/` | Calculator programs in C and eZ80 assembly, one folder each |
| `reference/` | Python integer references (the oracles) |
| `compiler/` | IR export, AppVar packing, cycle cost model, kernel selection |
| `train/` | Host training scripts (MNIST, Stage 2 teacher, ternary student) |
| `experiments/` | One folder per experiment, E001 to E027, each with its own README |
| `golden/` | Golden vectors for bit-exact checks |
| `tools/` | CEmu runner, result-block decoder, archive sector model |
| `docs/` | `PROJECT_OVERVIEW.md` and technical notes |
| `tests/` | 54 test files, 214 fast tests. Run `make -C tests fast` |

The autonomous agent is idle (`agent_state/IDLE_WAITING_FOR_HUMAN`). It has no digital tasks left from the old
plan. Its Claude Code sign-in expires around 2026-11-16 (human queue item H006).

---

## 3. What is already built and measured

All results below are `[CEmu-standin-rom]` unless marked `[host]`.

| Model or component | Calculator program | Result | Speed |
| --- | --- | --- | --- |
| INT8 MNIST MLP | `calc/infer_mnist_int8_mlp` | 97.7% on 1,000 images, 0 logit mismatches | about 62 ms per image with MLT assembly, 295 ms in plain C (4.78x) |
| MNIST logic-gate network | `calc/infer_logic_gate_network` | 95.35% (target was 97%) | not recorded here |
| stories260K (Karpathy, Llama architecture) | `LLAMAI` | 32 greedy tokens identical to golden, writes real text | 15.72 s per token |
| Stage 2 ternary LM | `S2FWD` | 32 tokens bit-exact over 3 runs | 136.75 s per token |
| Stage 2 mixed INT8/ternary | `S2MIX` | 32 tokens bit-exact, fits 42 sectors | 127.6 s per token |
| Integer BPE tokenizer | `S2TOK` | matches host | |
| Cost model | `compiler/estimate_kernel_cycles.py` | 1.11% mean error on five held-out networks | |
| Teacher LM, 4.2M parameters | `[host]` | 1.322 nats validation loss on TinyStories | 3.2 h training |
| Ternary student | `[host]` | 1.530 nats (distillation plus QAT) | |

**Stage 2 model shape:** dim 256, 6 layers, 8 query heads, 2 KV heads (KV dim 64), hidden 640, vocabulary 1024,
tied embedding and output head, ternary weights with group-128 scales, 128-position context. Archive use is
1,341,952 bytes. KV cache is 98,304 bytes of RAM.

### Lessons already learned (do not repeat these)

- Post-training quantization fails at this size: 5.194 nats, against 1.530 for distillation plus QAT and 1.950
  for QAT from random init (E017).
- Hadamard rotation made the ternary student slightly worse (E016).
- A mirror-descent quantizer lost to the plain straight-through estimator (E018).
- A ternary lookup-table kernel was 5.13x slower than the INT8 MLT kernel on the same layer (E023). **This was
  plain C against hand assembly, so it is not a fair verdict on lookup tables.** Treat it as a possible false
  negative.
- Stage 2 is slow because it runs in plain C with 64-bit software arithmetic. The INT8 requantization path
  dominates (STATE.md, open problem 3).
- `timer_Get()` hangs on a `TIMER_CPU` timer. Use `timer_GetSafe(2, TIMER_UP)`.
- The toolchain headers have no call that starts another program, so the launcher is a menu only.
- Keypad codes are not contiguous. Map keys explicitly.
- Unsigned Apps cannot be installed on the stand-in ROM, and arTIfiCE does not cover OS 5.3.

---

## 4. The new goal

> **Scope change, 2026-11-17 (owner decision):** the goal is now a tool-using model that picks the right saved
> formula or tool (or a chain of tools) for each task, and says plainly when a request is out of scope. See
> `docs/STAGE3_SCOPE_TOOL_USE.md`, which supersedes the chatbot goal below. Hardware limits, rules and labels in this
> file still apply.

**Build an interactive chatbot that runs on the calculator at roughly 2 to 3 tokens per second, verified
bit-exact, then film it on the real device.** It should be impressive to both technical peers and recruiters.
Accuracy matters less than speed, but replies must be reasonably correct.

### Product decisions made by the owner

| Decision | Detail |
| --- | --- |
| Personality | None. A neutral assistant with no name, feelings or small talk beyond a plain greeting |
| Default reply style | About 85% ASD-STE100 (Simplified Technical English), 15% normal English, unless the user asks otherwise |
| Style switching | A hidden `<ste>` or `<normal>` control token set by the runtime. A small fixed set of requests ("talk normally", "use STE", "shorter", "more detail") flips it |
| Memory across sessions | None. The conversation state clears on exit |
| Math | The model writes `<calc>3*12</calc>`, and a small integer evaluator on the calculator computes the answer |
| Typing help | Dictionary autocomplete shown above the five top keys (`y=`, `window`, `zoom`, `trace`, `graph`) |
| STE checker script | Not wanted. Do not build one |
| Reply length | Hard cap per reply, starting at 45 tokens. Short replies fit the screen and keep more turns inside the 128-token window. Tune the cap after seeing real replies |
| Training text source | OpenAI, called through the owner's Codex account on a basic paid plan. Usage counts against that plan's limits, not per-token API billing. The owner has decided this use does not compete with OpenAI under its terms. That is his decision to make, not the agent's. The plan's current usage limits and terms are not verified here, so check them before any bulk run |
| Text written by Claude | Must not be used as training data or as a judge. Claude writes code, prompts, filters and tests only. **Owner override, 2026-11-12:** Claude-written conversations may be added to the training set. Each batch is labelled in its manifest (`datasets/stage3_chat/train/manual_merge_2026-11-12.json`). The eval sets are not changed, and Claude-written text is still not used as a judge. |

Before using the ASD-STE100 word list in any tool, check the specification's license terms.

---

## 5. Target model ("Stage 3"), provisional

The final shape is decided by the bake-off in step 11. This is the starting proposal.

| Part | Choice | Reason |
| --- | --- | --- |
| Vocabulary | 1,024 BPE tokens plus `<user>`, `<bot>`, `<end>`, `<calc>`, `<ste>`, `<normal>` | Keeps the output layer small. Tokenizer code exists |
| Width | 256 | Matches Stage 2 tooling |
| Layers | 8: 7 recurrent (minGRU) plus 1 attention layer | Recurrent layers cost the same every token and need almost no RAM. One attention layer lets the model look back at names and numbers |
| MLP | ReLU squared, 6 experts of 256 hidden per layer, a router picks 1 per token | Stores 6 times the capacity but computes one expert |
| MLP sparsity | Hard top-32 mask on the 256 hidden activations, **active during training and on the calculator** | Only 32 down-projection columns are read per layer. Training with the mask on avoids a train/inference mismatch. Ties break toward the lowest index so the result is bit-exact |
| Weights | Ternary (or 4-level `{-2,-1,0,+1}`), power-of-two scales | Requantization becomes a shift instead of a 64-bit multiply |
| Output layer | Class-factored: 32 classes of 32 tokens, INT8 with the MLT kernel. Score 32 classes, then the 32 tokens of the chosen class | 64 rows per token instead of 1,024 (16x less). Sampling a class and then a token is exact for this factored distribution. Token rows can stay tied to the embedding if rows are grouped by class |
| Attention | 128-token window, KV dim 64 | KV cache of about 16 KB |

| Budget (estimates) | Value | Limit |
| --- | --- | --- |
| Parameters stored | about 8.0M | |
| Parameters used per token | about 2.5M before the top-32 mask and class-factored head, roughly 1.8M with them. Recompute after step 11 | |
| Cycle budget | 2 to 3 tokens per second is 16M to 24M cycles per token, so only about 6 to 10 cycles per active weight | |
| Flash | about 2.1 MB | about 2.71 MB |
| RAM | about 55 to 60 KB | about 147 KB |
| Speed | about 0.3 to 0.6 s per token | goal: at most 1 s |

**Fallback:** 6 layers and 4 experts, about 4M stored. Same code, smaller config.
**Second fallback demo:** stories260K, which already works.

If the hybrid wins, the accurate description is "hybrid recurrent-attention model with mixture of experts", not
"transformer".

---

## 6. The plan, in order

Experiment numbers used in earlier conversation collided. **The numbering below supersedes all earlier
numbering.** Steps marked (human) need the owner.

### Phase A: unblock and measure

| Step | What | Why |
| --- | --- | --- |
| 1 (human) | Renew the Claude Code sign-in (H006) before 2026-11-16 | The agent chain stops without it |
| 2 (human) | Jailbreak the calculator with arTIfiCE v3 (H002) | OS 5.8.5 blocks native programs. Blocked until the calculator is available |
| 3 (human) | Run the device memory benchmark (H007) | Real flash and RAM read costs decide the kernel choice. The emulator uses a stand-in ROM |
| 4 | E028: profile `S2MIX` per operation, one hour at most | Confirms where the 128 s per token goes. Keep it short, because this model is being replaced |

### Phase B: data and tokenizer

| Step | What | Why |
| --- | --- | --- |
| 5 | Story data from SimpleStories (MIT license, about 2.1M stories, labelled by topic, theme and style) | Teaches basic English. Labels allow topic-conditioned generation. Earlier loss numbers on TinyStories (1.530) will not be comparable |
| 6 | Gold chat set: about 400 conversations written with GPT-6 Astra through the Codex account if the plan includes it (otherwise the strongest model the plan includes), reviewed by the owner by hand | Defines the exact target behaviour. Every bulk example copies its style |
| 7 | Bulk chat set: about 50,000 conversations from a small OpenAI model, called through the Codex account, with the gold set as few-shot examples, made in two passes: (a) generate the raw question and answer, (b) rewrite each bot reply with a dedicated STE-style prompt, the `<ste>` or `<normal>` tag and the length cap | Fine-tuning needs volume. One prompt that must invent content and obey style rules at once tends to drift from the style. Deduplicate, drop long replies, and evaluate every `<calc>` expression in code, discarding wrong answers. Output ChatML. Two passes roughly double the calls against the plan limit. The 50,000 figure is provisional: set the final count from the measured limit |
| 8 | Tokenizer: retrain the 1,024-token BPE on stories plus chat, with the six special tokens | Everything downstream depends on it, so fix it before any training |

**Data cost.** No pay-per-token API spend is planned. All OpenAI generation runs through the owner's Codex account
(basic paid plan), so the real constraint is the plan's usage limits, not dollars. Before step 7, generate a test
batch of about 100 conversations, record how much of the limit it used, and work out conversations per day. If
50,000 would take too long, shrink the bulk set or lean harder on SimpleStories. Set reasoning effort low to
stretch the limit. The earlier "under 80 USD" API estimate no longer applies.

### Phase C: teacher

| Step | What | Why |
| --- | --- | --- |
| 9 | E029: pretrain a 20 to 30M Llama-architecture teacher on stories | A student rarely beats its teacher, and the current teacher is only 4.2M |
| 10 | E030: fine-tune the teacher on chat in the existing trainer, with loss counted only on bot turns | Chat behaviour is learned once in an easy-to-train model, then copied by the student |

**Loss mask for `<calc>` results (steps 10 and 13).** The calculator runtime evaluates the expression and
injects the result tokens after `</calc>`. The model never has to predict them. Set the loss to zero on those
injected digits, in teacher fine-tuning and in student distillation. Without the mask the student spends
capacity memorizing arithmetic that the runtime does for it. Train it only to write `<calc>EXPR</calc>` and to
continue after the injected result.

### Phase D: architecture

| Step | What | Why |
| --- | --- | --- |
| 11 | E031: three-arm bake-off of small students (pure attention, hybrid, pure recurrent) at equal estimated cycles per token | Picks the design on the host before assembly is written for it. Include a chat test: held-out conversation loss, and whether a name is remembered after 10 turns |
| 12 | E032: add-ons tested one at a time on the winner: weight-free copy operator, per-layer embeddings versus six experts, shared anchor expert (64 always-on hidden units plus 192 routed, same active width), position of the attention layer | Each may add quality or speed cheaply. One at a time, so each effect can be attributed. Stop testing an add-on as soon as it shows no gain |

All bake-off arms use the class-factored head and the top-32 mask as the baseline. Run **one dense-head control**
and **one unmasked control** on the winner, to measure what each costs in quality.

Notes on the add-ons:
- **Shared anchor expert** stores less (6 x 192 routed instead of 6 x 256), so it trades capacity for stability.
- **Copy operator and the class-factored head interact.** A copied token may sit outside the chosen class.
  Implement copying as a separate choice (copy versus generate), not as a boost to dense logits.
- A head cannot be "reserved" as a copy head by decree in training. Either hard-code the copy operator or let
  attention learn it.

### Phase E: student

| Step | What | Why |
| --- | --- | --- |
| 13 | E033: distill the 8M 2-bit student from the chat teacher (distillation plus QAT, as in E017), with the top-32 mask and the `<calc>` loss mask active on every forward pass | This is the model that ships. Save checkpoints often and pick the best by held-out loss, because small recurrent models can degrade late in training |

Judge the student on free-running generation as well as loss: fraction of replies that end properly, repetition
rate, calc accuracy, and share of STE-style replies in each mode.

### Phase F: kernels (runs in parallel with phases B to E)

| Step | What | Why |
| --- | --- | --- |
| 14 | E034: shift requantization, and table lookups for ReLU squared, sigmoid and exp | Removes the 64-bit software math that dominates today. Expected to be the largest single speedup |
| 15 | E035: matmul kernel bake-off in assembly on one 256x256 layer, scored on cycles and on flash bytes read. Four arms: (a) bit-plane lookup, (b) byte-indexed 5-trit lookup, (c) byte-indexed 4-trit lookup (81 entries), (d) column-major active-skip with jump-table dispatch for the down-projection | Lookup tables replace multiplies. Different matrices suit different kernels, and the cost model picks per matrix. **Kill criterion:** if none is at least 3x faster than the INT8 MLT kernel on the same layer, fall back to MLT INT8 and the smaller model |

The generic matmul kernel can start now. Attention-specific assembly must wait for step 11.

**Which kernel suits which matrix (to be confirmed by E035):**

| Matrix | Input shared by | Likely kernel | Why |
| --- | --- | --- | --- |
| minGRU gate and candidate, router, expert up-projection | 4 matrices | 5-trit or bit-plane lookup | The table build is paid once and amortized |
| Attention Q, K, V | 3 matrices | 5-trit or bit-plane lookup | Same |
| Expert down-projection | 1 matrix, input is 32 nonzero of 256 | column-major active-skip | No table build, and 7 of 8 columns are never read from flash |
| Attention output projection | 1 matrix, dense input | 4-trit lookup | A cheaper table when it is used once |

**Assembly rules for every lookup kernel:**
- **16-bit table entries, split into a low-byte page and a high-byte page, each aligned to 256 bytes.** A sum of
  8 INT8 activations is at most 1,016 in magnitude, so 16 bits is enough. With the weight byte loaded into `L`,
  `HL` already addresses the entry: read `(HL)`, `inc h`, read `(HL)`. No index arithmetic.
- **Shadow registers (`EXX`) can hold the table pointers and accumulator** to avoid stack spills. Caution: on
  older TI calculators the OS interrupt handler uses the shadow registers and does not preserve them. Whether
  that holds on the CE is unverified here. Disable interrupts around the inner loop, or verify first. The
  toolchain ABI requires assembly routines to preserve `IX` and `SP` only.
- **Column-major kernel:** the 256 output accumulators live in RAM, so each weight costs more than in a lookup
  kernel. The saving comes from skipping columns, so measure it at 32 of 256 active.

### Phase G: calculator program

| Step | What | Why |
| --- | --- | --- |
| 16 | Python integer reference for the Stage 3 model | The oracle for everything after |
| 17 | Pack weights into AppVars with the existing packer and the 42-sector rule | Weights are read in place from archive |
| 18 | Calculator inference program: kernels, model logic, top-32 selection (a 256-bin count over INT8 values gives the threshold cheaply), `<calc>` evaluator that injects result tokens as input, prompt tokens skip the output layer | The product |
| 19 | E036: bit-exact check and timing in CEmu. **Gate G6:** 32 tokens identical to the reference and at most 1 s per token | Proves correctness and speed |

### Phase H: interface

| Step | What | Why |
| --- | --- | --- |
| 20 | Keypad text entry, backspace, scrolling chat screen, text printed while the next token computes. Draw glyphs with `graphx` or `fontlibc` straight to the visible buffer as each token is decoded, not with the OS text routines | A chatbot needs input. `keypadc` is available. Appending text needs no double buffering |
| 21 | Dictionary autocomplete: prefix tree of 2,000 to 3,000 words ranked by frequency, plus a small next-word table | Typing on a calculator keypad is slow |

### Phase I: device and release

| Step | What | Why |
| --- | --- | --- |
| 22 (human) | Warm-up device runs of MNIST and stories260K (H008, H010) | Already scripted. Verifies the device path |
| 23 (human) | Run the chatbot on the real calculator and film it | Turns the emulator claim into a device claim |
| 24 | Write-up with labelled evidence, plus E037: time eZ80-ai in the same CEmu harness | A direct comparison for the headline |

---

## 7. Deferred and cut

### Deferred (revisit only if the condition is met)

| Item | Condition |
| --- | --- |
| Ternary versus 4-level weights | After step 15. The byte-indexed kernel supports ternary only |
| Two-stage distillation (big teacher, then a full-precision copy of the student, then the 2-bit student) | Only if step 13 misses the quality target |
| Batch prefill of the prompt (read each weight matrix once for several prompt tokens) | After E035. Valid for this architecture, because minGRU gates do not depend on the previous state, so layers can be processed one at a time across tokens. But each token's lookup tables take 16 to 25 KB, so only about 4 tokens fit in RAM at once, and flash wait time is a minority of the per-lookup cost. Expect a modest gain, not 3 to 4x |
| Type-ahead (the model reads each word as it is typed, with state rollback) | Version two |
| Interpretability work: neuron census, top 25% versus bottom 75% study, importance-ranked pruning, light post-training, neuron surgery | A separate research project after the demo |
| Sherry 1.25-bit weight packing | Only if flash runs short |

### Cut, with reasons

| Item | Reason |
| --- | --- |
| Fast version of the old Stage 2 | Needs kernels the new model will never use |
| Device run of the old Stage 2 (H011) | Over two minutes per token, and being replaced |
| Coprocessor timing (H012) | The ARM coprocessor is out of scope. Replacing its firmware risks the device |
| Full weight forensics (55 to 60 GB download) | Unrelated to this goal |
| GRPO reward training | Plain fine-tuning should learn `<calc>` use. Reconsider only if calc accuracy is low |
| SODA dialogues | Personality-heavy social chat, the opposite of the neutral style wanted |
| TinyStories alongside SimpleStories | Redundant |
| Trigram hashing input | Throws away word order |
| Soup, Brevitas, Unsloth | The existing trainer already covers the need |
| Persistent memory across sessions, chatbot persona | Owner decision |
| Leaked third-party material of any kind | Never use it. Public sources only |

---

## 8. Prior art and the tricks taken from it

| Project | Hardware | Model | Speed | Link |
| --- | --- | --- | --- | --- |
| ChatGBC | Game Boy Color, 4.19 MHz | about 374K, minGRU plus 4 experts, ternary | 0.46 s per token | https://github.com/crashtheuniverse/chatgbc |
| eZ80-ai | TI-84 Plus CE | character-level MLP on hashed trigrams, 2-bit weights (size not published on its page) | not published | https://github.com/tornadus/ez80ai |
| Z80-uLM | Z80, CP/M | about 40 KB total | | https://github.com/HarryR/z80ai |
| ChatTLM | TI-Nspire CX II (ARM, 396 MHz) | 10.9M, int8, tool calls for arithmetic | not stated | https://github.com/alex-messerlian/nspire-tlm |
| ternary.c64 | Commodore 64 | 688K ternary Llama | about 40 s per word | https://github.com/demartinogiuseppe/ternary.c64 |
| bitnet-6502 | BBC Micro | about 52K ternary Mamba | minutes per generation | https://mattbeton.com/blog/bitnet-6502.html |
| Elyan Labs | NES, Genesis, N64, GBC | various | Genesis 2.21 tokens per second | https://elyanlabs.ai/retro-transformers.html |
| esp32-ai | ESP32-S3 (different class) | 28.9M with per-layer embeddings | about 9.9 tokens per second | https://github.com/slvDev/esp32-ai |

"Biggest language model on a calculator" is already taken by ChatTLM on a much faster ARM calculator. The claim
here must be specific to the TI-84 Plus CE and the eZ80.

| Trick | From | Used in step |
| --- | --- | --- |
| Power-of-two scales so requantization is a shift, with learned shifts frozen halfway through training | ChatGBC, bitnet-6502 | 13, 14 |
| Lookup tables built once per input vector and shared by every matrix reading that input | ternary.c64, ChatGBC, T-MAC, bitnet.cpp | 15 |
| ReLU squared MLP with one expert per token | ChatGBC | 11, 13 |
| Activations as byte tables | ChatGBC, ternary.c64 | 14 |
| Prompt tokens update state but skip the output layer | ChatGBC | 18 |
| Model writes a tool call, the runtime does the arithmetic | ChatTLM | 7, 18 |
| Output layer kept at higher precision than the rest | bitnet-6502 | 13 |
| Sampling with an exp table and a fixed seed | bitnet-6502 | 18 |
| Print characters while the next token computes | ChatGBC | 20 |
| Weights read in place from archive | eZ80-ai, already in ECLIPSE | 17 |
| Low-bit weights win on memory traffic, so count flash bytes read | Elyan Labs | 15 |
| Loss masked to bot turns | TinyTalk | 10 |
| Class-factored (hierarchical) output layer | classic language-model technique | 12 |
| Per-layer embeddings: extra capacity that is only a table lookup | Gemma 3n, esp32-ai | 12 |

### Kernel sketch for step 15

```text
bit-plane:      split each 8 weights into a plus-byte P and a minus-byte N
                T[m] = sum of activations whose bit is set in m   (256 entries per 8 inputs)
                partial sum = T[P] - T[N]                          2 lookups per 8 weights, 2.0 bits per weight

byte-indexed:   pack 5 ternary weights into one byte (243 combinations)
                the byte indexes a 243-entry table per 5 inputs    1 lookup per 5 weights, 1.6 bits per weight

for one 256x256 matrix:   bit-plane 16,384 lookups, 8,192 table entries
                          byte-indexed 13,312 lookups, 12,636 table entries
```

---

## 9. Risks and open questions

1. **The calculator is not available.** Steps 2, 3, 22 and 23 wait on it. Everything else runs in CEmu.
2. **Emulator timing may not match the device.** The stand-in ROM is OS 5.3 and not a Python edition. Treat
   emulator speedups as relative.
3. **Every speed estimate is unmeasured.** E028, E034 and E035 replace them with real numbers.
4. **Lookup kernels may not beat MLT on the eZ80.** E023 says no, but unfairly. E035 settles it.
5. **One 8M model must do stories and chat.** Capacity may be too thin. Compare a chat-only student if quality
   is poor.
6. **Tiny chat models blend sentences and invent facts.** Keep the scope narrow and test for it.
7. **Skipping weak activations can break stopping behaviour.** A pasted paper summary reported that a model
   trained dense and then sparsified kept second-guessing and never stopped. Training the student with the
   top-32 mask on from the start removes that mismatch by construction, but it is not a guarantee. Keep
   measuring end-of-reply rates.
8. **Keypad input was called a toolchain limit** in STATE.md. `keypadc` exists and the launcher already reads
   keys, so find out what the actual limit was before step 20.
9. **Open question for the owner:** if the hybrid wins the bake-off, is "hybrid model" acceptable, or should the
   demo keep a pure transformer at some speed cost?
10. **The top-32 mask may cost quality at this size.** The source result is from a 35B model. The unmasked
    control in step 12 measures the cost. If it is too high, try top-48 or top-64.
11. **ReLU squared does not give high sparsity for free.** A review claimed 85 to 92% natural zeros. That is
    unverified, and plain ReLU-family activations usually give far less. The plan relies on the enforced mask,
    not on natural sparsity.
12. **The Codex plan's usage limits may cap the chat data.** A basic paid plan is metered by usage windows, not
    by tokens bought, and its exact limits and which models it includes are not verified here. Measure a test
    batch first (see the data cost note in phase B). If Astra is not on the plan, the gold set uses the
    strongest model that is.

---

## 10. Review log (2026-11-12, external review of this plan)

An outside review proposed upgrades. Each was checked before being merged.

| Proposal | Verdict | Where it went |
| --- | --- | --- |
| Column-major active-skip for the down-projection, moved out of "deferred" | Adopted | Step 15 arm (d) |
| Top-32 activation mask active during distillation | Adopted | Section 5, step 13 |
| Page-aligned split 16-bit lookup tables | Adopted | Step 15 rules |
| 4-trit (81-entry) table for single-use inputs | Adopted as a low-priority arm | Step 15 arm (c). Only one matrix per layer type benefits |
| `EXX` shadow registers in the inner loop | Adopted with an interrupt caution | Step 15 rules |
| Class-factored 32 x 32 head as the baseline, INT8 | Adopted, with a dense-head control | Section 5, step 12 |
| Shared anchor expert plus routed experts | Adopted as an add-on to test, not as the baseline | Step 12 |
| Copy or induction mechanism for names | Already in the plan. Notes added | Step 12 |
| Loss mask on digits after `</calc>` | Adopted. An important fix | Steps 10 and 13 |
| Two-pass generation with an STE rewrite and a length cap | Adopted | Step 7, section 4 |
| Batch prefill of the prompt | Deferred, with corrections | Section 7 |
| Draw text with `graphx`, not OS routines | Adopted without double buffering | Step 20 |
| Owner update: OpenAI calls go through his Codex account on a basic paid plan, not a pay-per-token API key | Adopted | Rule 7, section 4, steps 6 and 7, data cost note, risk 12 |

**Claims in the review that were wrong or unverified (do not repeat them):**

| Claim | Problem |
| --- | --- |
| The 4-trit table cuts table-build cost by 3.1x | For a 256-wide input it is 64 x 81 = 5,184 entries against 52 x 243 = 12,636, which is 2.4x |
| Reading the dense head's 131 KB of flash costs about 15% of the token budget | 131,072 bytes x 5 cycles is about 655K cycles, which is 3 to 4% of 16M to 24M. The head's total cost including compute is larger, so the change is still worth making |
| Column-skip gives 6 to 8x on the down-projection | 8x fewer columns are read, but each weight costs more in a column-major kernel. The net gain must be measured |
| Batch prefill gives 3 to 4x faster prompt ingestion | Not supported. See section 7 |
| Top-32 distillation means "zero" stopping risk, and the upgrades "guarantee" gate G6 | Nothing is guaranteed before measurement |
| ReLU squared gives 85 to 92% exact zeros naturally | Unverified. See risk 11 |
| The source model has an always-on shared expert | Not in the material the owner supplied. The idea is still a known pattern and is tested in step 12 |
| The screen shows 36 characters by 14 lines | Depends on the font. Measure with the font chosen in step 20 |

---

## 11. Glossary

| Term | Meaning |
| --- | --- |
| AppVar | A named data file in the calculator's archive, at most about 64 KB |
| arTIfiCE | The jailbreak that lets native programs run on recent OS versions |
| CEmu | The TI-84 Plus CE emulator. Run headless here for deterministic checks |
| Distillation | Training a small student to match a larger teacher's output probabilities |
| Expert, router | One of several parallel MLP blocks, and the small layer that picks which one runs |
| Golden vectors | Reference outputs the calculator program must reproduce exactly |
| H-items | Tasks in `agent_state/HUMAN_QUEUE.md` that only the owner can do |
| minGRU | A simplified gated recurrent layer with a fixed-size state |
| MLT | The eZ80's 8x8 multiply instruction |
| QAT | Quantization-aware training: training with the low-bit weights in the loop |
| STE (style) | ASD-STE100 Simplified Technical English. Not to be confused with the straight-through estimator |
| Ternary | Weights limited to -1, 0, +1 |
