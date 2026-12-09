# P6 ablation register

Every number here is copied from a results file in `experiments/`. `tests/test_p6_ablation_numbers.py`
reads those files and fails if a quoted number disagrees. Labels: `[CEmu-standin-rom]` is the
stand-in ROM in the emulator, `[host-MPS]` is the host training run, `[host]` is host-only
accuracy. No row is a device result (H007 to H011 are open).

| Ablation (manual section 9, P6) | Compared | Measured result | Source | Verdict |
| --- | --- | --- | --- | --- |
| Zero-point trick | rung 1 plain C 13,485,088 cycles vs rung 2 zero-point C 13,158,190 cycles | saving 2.42 % (hypothesis threshold 5 %) | E006 `results.csv`, `summary_rungs.md` [CEmu-standin-rom] | Falsified: saving below 5 % |
| Hand-written MLT assembly (rung 3) | rung 2 vs rung 3 MLT assembly 2,961,364 cycles | rung 3 is 4.44 x faster than rung 2 | E006 `summary_rungs.md` [CEmu-standin-rom] | Holds (band 4 x to 10 x) |
| Evolved kernel (rung 4, OpenEvolve) | seed vs 31 candidate evaluations | 1 of 31 accepted (the seed); no candidate beat the seed; 21 failed to assemble | E006 `conclusions_rung4_evolved.md` [CEmu-standin-rom] | Falsified: no faster bit-exact kernel found |
| Flash-resident weights | layer weights in RAM 9,628,266 cycles vs archived AppVar 9,710,186 cycles | archive costs 81,920 cycles (0.851 %) | E004 `results.csv` [CEmu-standin-rom] | Holds: matches the E003 prediction (ratio 1.000) |
| VRAM borrowing, weights | layer weights in RAM vs VRAM, both 9,628,266 cycles | 0 cycles difference | E004 `results.csv` [CEmu-standin-rom] | Weights in VRAM cost nothing extra on the stand-in ROM |
| VRAM borrowing, Stage 2 KV cache | Stage 2 KV code arrays (2 x 98,304 bytes) in VRAM at 0xD40000 | not timed. The static window overflowed by 75,723 bytes at 128 positions, so VRAM was used to link | DECISIONS.md (pass 15); `docs/stage2_memory_budget.md` | Open: no timing ablation. The cost on a run is still unmeasured |
| Cost-based kernel selection | cost model picks plain C (13,485,088 cycles) vs best fixed kernel MLT (2,961,364 cycles) | selected kernel is 4.55 x slower than the best fixed kernel | E010 `results.csv`, `summary.md` [CEmu-standin-rom] | Falsified as a win; the G4 criterion stays UNMET |
| Hadamard rotation | no rotation vs Hadamard, ternary g128 student | final validation 1.530352 nats (no rotation) vs 1.553538 nats (Hadamard); sign agreement 0.979 vs 0.788 | E016 `results.csv`, `conclusions.md` [host-MPS] | Falsified: rotation is worse; no rotation is the winner |
| LUT kernels, ternary | ternary LUT layer (S2LUTOP, plain C, includes input quantization and table build) vs INT8 zero-point MLT layer (ZPMLT, assembly), same 256 -> 640 codes and activations | LUT 74,275 ticks (32 kHz) = 2.2667 s median; MLT 14,472 ticks = 0.4417 s median; LUT / MLT 5.13 x; 0 mismatches in both (host-exact). 31 runs after 1 warm-up | E023 `results.csv`, `summary.md`, `conclusions.md` [CEmu-standin-rom] | Holds for the existing implementations: LUT plain C is 5.13 x slower than MLT assembly on this layer. Not a verdict on the LUT method (no tuned LUT kernel) |

Notes:
- The "Cost-based kernel selection" row uses the E010 measured table, which has the same cycles as E006.
- Accuracy rows from E007 are host fake-quant forwards, not integer references, and are not used here.
- Reproducing these numbers on the physical calculator is G5 work (blocked on the human queue).
