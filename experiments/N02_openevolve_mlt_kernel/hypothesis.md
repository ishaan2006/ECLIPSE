# N02: OpenEvolve optimization of the eZ80 MLT dot-product kernel (`[CEmu-ti84ce-os5.8.2]`)

Written: 2026-11-17 (before running OpenEvolve).

## Seed and baseline

- **Seed program:** `calc/infer_mnist_int8_mlp/asm/dot_row_mlt.s` (`_dot_row_mlt_sum`), wrapped in `experiments/N02_openevolve_mlt_kernel/initial_program.s`.
- **Target environment:** Headless CEmu booting the real TI-84 Plus CE Python OS 5.8.2.0029 ROM (`eclipse_private/calculator.rom`, ASIC revision M / `revision=3`, `python=1`, serial flash with 8 KB cache) from saved state `eclipse_private/cemu_state_headless_artifice.ce`. Label: `[CEmu-ti84ce-os5.8.2]`.
- **Measured seed baseline (`[CEmu-ti84ce-os5.8.2]`):**
  - `mlp_inf1_med`: `2,859,950` cycles (`min=2,859,950`, `max=2,859,950`, `ovh=184`)
  - `golden100_mism`: `0`
  - `all1000_mism`: `0`
  - `correct_1000`: `977`
  - `logits_fnv1a32`: `1676068399` (exact match to `build/P2-T04/manifest.json`)

## Mechanism for improvement (`I162` in `ECLIPSE_AI_IMPROVEMENTS.md`)

1. **Instruction-fetch bottleneck:** In RAM, each opcode byte fetched costs ~4 CPU cycles. The seed loop in `dot_row_mlt.s` executes 23 bytes of instructions per multiply-accumulate (MAC):
   - Indexed loads `ld b, (ix+0)` (3 bytes) and `ld c, (iy+0)` (3 bytes) plus `inc ix` (2 bytes) and `inc iy` (2 bytes).
   - Redundant upper-byte clearing (`ld hl, 0` [4 bytes in ADL mode], `ld l, c` [1 byte], `ld h, b` [1 byte], `add hl, de` [1 byte], `ex de, hl` [1 byte]), because `mlt bc` on the eZ80 (and in CEmu `cpu.c`) already clears bits 16..23 of `BC`.
2. **Direct pointer addressing and `add ix, bc`:** Using `HL` and `DE` as the two input pointers (`ld b, (hl)` [1B], `inc hl` [1B], `ld a, (de)` [1B], `inc de` [1B], `ld c, a` [1B], `mlt bc` [2B], `add ix, bc` [2B]) cuts the MAC body from 23 bytes to 9 bytes.
3. **Loop unrolling and zero-activation handling:** Unrolling the inner loop (e.g., by 8, 16, 32, or 64, since all layer widths in the 256-64-64-10 MLP are multiples of 64) removes loop-control overhead (`dec` + `jr nz`), and optional zero-activation skipping can bypass flash reads and `mlt bc` on zero ReLU/pixel inputs.

## Falsifiable predictions

1. **Existence of a faster bit-exact kernel:** OpenEvolve (`gpt-6.2-sol` via `codex_app_server`) will find at least one candidate that is 100% bit-exact on all 1,000 test images (`all1000_mism == 0`, `golden100_mism == 0`, `logits_fnv1a32 == 1676068399`) with `mlp_inf1_med < 2,859,950` cycles `[CEmu-ti84ce-os5.8.2]`.
2. **Magnitude of speedup:** The best bit-exact evolved kernel will achieve `combined_score >= 1.35` (at least 1.35x speedup over the seed, i.e., `mlp_inf1_med <= 2,118,481` cycles `[CEmu-ti84ce-os5.8.2]`). **Falsified** if the best bit-exact candidate scores `< 1.35`.
3. **Verification & negative control:** Any candidate that corrupts an accumulator or skips a non-zero product will fail the 1,000-image bit-exactness check (`all1000_mism > 0` or `logits_fnv1a32 != 1676068399`) and receive `combined_score = 0.0`.
