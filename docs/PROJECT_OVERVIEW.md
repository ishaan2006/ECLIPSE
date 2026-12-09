# ECLIPSE: machine learning on a TI-84 Plus CE Python calculator

**Status:** software complete and verified bit-exact in the CEmu emulator. Physical-calculator runs are scripted and
queued (H007 to H012) and have not been done yet, so this document makes no on-device claim.
Every number below carries a label: `[host]` (laptop), `[CEmu-standin-rom]` (headless CEmu on a stand-in ROM, OS 5.3,
not a Python edition), or `[device]` (physical calculator, none yet).

## 1. What this is

ECLIPSE is an open research platform that runs neural networks, including a small language model that writes
children's stories, on an unmodified TI-84 Plus CE graphing calculator. The calculator has an eZ80 CPU at 48 MHz,
no floating-point unit, about 154 KB of user RAM and about 3 MB of archive flash. No hardware is added to it.
The project covers the whole path: training models on a laptop, converting them to integer-only form, a compiler and
cost model that choose fast kernels, hand-written eZ80 assembly, and measured experiments.

## 2. Why it is hard

- No FPU: every number is an integer. The clang eZ80 compiler does not even emit the hardware 8x8 multiply (MLT),
  it calls library routines instead (416 cycles per 8-bit multiply, measured), so fast code needs hand assembly.
- `int` is 24 bits wide, flash is read through a cache, programs cannot exceed about 61 KB of static data, and
  archive space comes in 64 KB sectors (42 usable, measured in E026).
- Results must be reproducible: the emulator is deterministic, so every program is checked against a host integer
  reference, token for token and hash for hash.

## 3. What was built

1. **Measurement loop:** a headless CEmu runner, a result-block protocol the host reads out of emulated RAM, a CPU
   cycle timer harness, and three microbenchmark experiments (instruction costs, memory costs, hardware profile).
2. **Integer references (the oracles):** Python integer-only versions of an INT8 MNIST classifier, a logic-gate
   network, a Llama-style transformer (stories260K) and a ternary Stage 2 language model. Calculator programs are
   accepted only when they match these exactly.
3. **Calculator programs (C and eZ80 assembly):** MNIST MLP (plain C, zero-point trick, MLT assembly), logic-gate
   network interpreter, stories260K LLM (`LLAMAI`), Stage 2 ternary LLM (`S2FWD`), mixed INT8/ternary Stage 2
   (`S2MIX`), an integer BPE tokenizer (`S2TOK`), a launcher menu, text display.
4. **Compiler and cost model:** IR export, AppVar packing for archive flash, a cycle cost model fitted from
   measurements, and kernel selection from it.
5. **Training (host):** a 4.2M-parameter teacher language model on TinyStories, and ternary (1.58-bit, group-128)
   students trained by distillation plus quantization-aware training, with ablations of Hadamard rotation,
   initialization and quantizer type.
6. **Weight forensics:** a tool and an experiment comparing a commercial 1-bit model to its base model (E019).
7. **Quality gates:** 54 test files, 214 fast tests passing, lint clean, 250 commits, and a clean-clone
   reproduction of the headline numbers.

## 4. Results and evidence

| Claim | Number | Label | Evidence |
| --- | --- | --- | --- |
| stories260K runs on the integer calculator program | 32 greedy tokens identical to the golden path, 512-logit hash equal at all 32 positions | CEmu-standin-rom | `experiments/E020_stories260k_inference`, FACTS.md |
| It writes real text | "Once upon a time, there was a little girl named Lily..." decoded on the calculator program, bytes equal to the host decode | CEmu-standin-rom | `reference/stories260k_text_decode.py` |
| stories260K speed | 15.72 s per token (0.064 tokens/s), 3 runs identical to one tick | CEmu-standin-rom | E020 |
| INT8 MNIST MLP accuracy | 97.7 % on 1,000 test images, 0 logit mismatches against the host reference | CEmu-standin-rom | `build/P2-T04/manifest.json` |
| MNIST kernel speedup | plain C 14,157,630 cycles (295 ms) vs MLT assembly 2,961,364 cycles (about 62 ms): 4.78x | CEmu-standin-rom | E006 |
| Cost model accuracy | 1.11 % mean error on five held-out networks | CEmu-standin-rom | E009 |
| Stage 2 ternary LLM | 32 tokens bit-exact over 3 runs, 136.75 s per token | CEmu-standin-rom | E021 |
| Mixed INT8/ternary Stage 2 | 32 tokens bit-exact, 127.6 s per token, 6.7 % faster, within the measured 42-sector archive limit | CEmu-standin-rom | E027 |
| Teacher language model | validation loss 1.322 nats, coherent stories, 3.2 h training | host (Apple GPU) | E022 |
| Ternary student | 1.530 nats (distillation + QAT) vs 5.194 (post-training quantization) vs 1.950 (QAT from random) | host | E017 |
| Ternary LUT kernel vs INT8 MLT, same layer | LUT is 5.13x slower in the current implementation (plain C vs hand assembly, not a tuned comparison) | CEmu-standin-rom | E023 |
| Commercial 1-bit model forensics | signs agree with the base model in about 75 % of weights; flips concentrate on small weights | host | E019 |
| Reproducibility | headline numbers identical in a fresh clone | CEmu-standin-rom | `docs/clean_clone_reproduction.md` |

## 5. Findings that were not what the plan expected (kept on purpose)

- Hadamard rotation made the ternary student worse (1.5535 vs 1.5304 nats), against the prediction (E016).
- A mirror-descent quantizer lost to the plain straight-through estimator (1.6439 vs 1.5304 nats, E018).
- INT4 and ternary MNIST accuracy came in below their predictions (E007). The logic-gate network reached 95.35 %,
  under its 97 % target.
- The mixed-kernel speedup was 6.7 %, not the predicted 11 to 21 % (E027).
- Every experiment commits its hypothesis before the run and reports falsified predictions.

## 6. Honest limits

- **No on-device result yet.** All timing and bit-exactness evidence is from CEmu on a stand-in ROM (OS 5.3, not a
  Python edition). The target calculator runs OS 5.8.5. Device behaviour of the archive rule, the cache and the
  library loader is unverified. The cycle counts are not claims about the real calculator.
- Stage 2 is far slower than the original goal (about 1 token per second): roughly 128 to 137 seconds per token in the
  emulator. The speed objective was met only in the relative sense (mixed vs all-ternary).
- Gates G1, G2 and G5 are open until the device runs are done. G3 and G4 are met at the emulator level.
- Results are single-seed, single-budget unless stated.

## 7. How to turn this into a verified on-device claim

With the calculator back, follow `agent_state/HUMAN_QUEUE.md`: jailbreak (arTIfiCE v3 on OS 5.8.5), then H007
(benchmarks), H008 (MNIST MLP), H010 (stories260K), H011 (Stage 2). Each item is a short numbered procedure and says
what file to paste back. After H008 and H010 succeed, the statement "runs on the calculator" becomes true and
measured, and the agent can fill the `[device]` rows.

## 8. Wording you can use today (accurate)

- One line: "Built a toolchain that runs integer-only neural networks, including a small language model, on a TI-84 Plus CE
  (eZ80, 48 MHz, no FPU); every program is bit-exact against a Python reference in the CEmu emulator."
- Resume bullet: "Wrote eZ80 assembly and C kernels for INT8 inference on a calculator CPU, a 4.8x speedup over compiled
  code, and a cost model within 1.1 % of measured cycles; verified bit-exact on 1,000 MNIST images and a 32-token
  language-model generation in an emulator."
- Interview-safe sentence: "It runs in the emulator today; I have the on-device runs scripted and I am waiting to
  do them on my physical calculator."
