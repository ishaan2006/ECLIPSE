# E006 rung 4 conclusions: OpenEvolve search on the MLT kernel ([CEmu-standin-rom])

Run: experiments/E006_int8_kernel_ladder/source/run_mlt_kernel_evolution.py, 30 OpenEvolve iterations, local model
qwen2.5-coder:7b through Ollama. 31 candidate evaluations including the seed. Raw log: raw/rung4_candidate_metrics.jsonl.

| outcome | count |
| --- | --- |
| build failed (assembler "illegal operand") | 21 |
| built, bit mismatch on 1000 images | 9 |
| bit-exact | 1 (the seed itself, 2961364 cycles, score 1.0) |

Predictions in hypothesis_rung4_evolved.md:
1. At least one bit-exact faster candidate: FALSIFIED. No accepted candidate beat the seed.
2. Best accepted candidate at least 5 % faster: FALSIFIED (best score 1.0; no improvement).
3. No candidate more than 3x faster: holds, vacuously (no candidate was faster at all).
4. Acceptance below 50 %: holds (1 of 31 accepted, and that one is the seed).

Interpretation: a 7B coder model writing eZ80 assembly from scratch almost never produces assembling code (all 21
build failures are the same assembler error). The seed-level kernel is not improved by this search at this budget.
This does not show that no faster MLT kernel exists; it shows that this search setup does not find one in 30 steps.
A different seed-based mutation search (for example, editing only the loop body with a fixed list of rewrites)
would test the mechanism more directly. Not done here (YAGNI until a task needs it).

Device status: none. These are emulator numbers only.
