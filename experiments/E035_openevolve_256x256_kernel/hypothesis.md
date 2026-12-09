# E035-OE: OpenEvolve optimization of the Stage 3 256x256 ternary matrix-vector multiply kernel (`[CEmu-ti84ce-os5.8.2]`)

Written: 2026-11-17 (before running OpenEvolve).

## Seed and baseline

- **Seed program:** `experiments/E035_openevolve_256x256_kernel/initial_program.c` (MLT baseline from `calc/stage3_kernel_bakeoff/src/main.c`).
- **Target environment:** Headless CEmu booting the real TI-84 Plus CE Python OS 5.8.2.0029 ROM (`eclipse_private/calculator.rom`, ASIC revision M / `revision=3`, `python=1`, serial flash with 8 KB cache) from saved state `eclipse_private/cemu_state_headless_artifice.ce`. Label: `[CEmu-ti84ce-os5.8.2]`.
- **Measured seed baseline (`[CEmu-ti84ce-os5.8.2]`):**
  - `kern_ticks`: `5,551` 32,768 Hz ticks (`min=5551`, `max=5552`, ~169.4 ms per 256x256 matmul)
  - `kern_mism`: `0` (256/256 rows match `T10GO` bit-exact)

## Mechanism for improvement

1. **Zero-point / `MLT` overhead removal:** The seed calls `dot_row_mlt_sum()` 256 times via C globals, and `dot_row_mlt.s` uses 23 bytes of opcode per MAC (`ld b,(ix+0)`, `ld c,(iy+0)`, `ld hl,0`, etc.). Inlining an optimized eZ80 assembly block (`__asm__`) or restructuring the ternary matmul (e.g., 2-bit packed ternary / sparse column-major with direct pointer additions / unrolled `MLT` with `HL`+`DE` pointers) can cut instruction-fetch cycles dramatically.
2. **Serial flash cache & RAM budget:** On OS 5.8.2 (ASIC revision M), flash reads go through an 8 KB 2-way set-associative cache (32-byte lines). Keeping hot weight metadata or compact packed weights in RAM (within TI-84 Plus CE's ~150 KB free user RAM) or streaming sequentially with minimal code bytes avoids cache thrashing.
3. **Zero-activation skipping / sparsity:** Skipping zero activations (`activations[col] == 0`) or pre-filtering nonzero activations before scanning rows avoids unnecessary work when activations are sparse.

## Falsifiable predictions

1. **Existence of a faster bit-exact kernel:** OpenEvolve (`gpt-6.2-sol` via `codex_app_server`) will find at least one candidate with `kern_mism == 0` and `kern_ticks < 5,551` `[CEmu-ti84ce-os5.8.2]`.
2. **Magnitude of speedup:** The best bit-exact candidate will achieve `combined_score >= 1.50` (`kern_ticks <= 3,700` ticks `[CEmu-ti84ce-os5.8.2]`). **Falsified** if the best bit-exact candidate scores `< 1.50`.
3. **Integrity check:** Any candidate that pre-bakes `T10A` / `T10GO` or fails bit-exactness on `T10GO` is rejected (must compute dynamically from `activation_payload` / `activations[]` and `weight_payload[0..1]`).
