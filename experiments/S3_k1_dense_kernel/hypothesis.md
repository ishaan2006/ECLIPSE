# S3-K1: Dense Kernel K1 Optimization on Real Exported Stage 3 Layers (`[CEmu-ti84ce-os5.8.2]`)

Written: 2026-11-17 (before running iterations).

## Seed & Shapes

Evaluated on real exported INT8 weights from `build/S3-T20/stage3_t17_integer` across all 4 Stage 3 shapes:
1. `sequence_mixers.0.gate_proj`: `256 × 256` (`shift = 9`)
2. `sequence_mixers.3.k_proj`: `64 × 256` (`shift = 10`)
3. `sequence_mixers.3.o_proj`: `256 × 64` (`shift = 8`)
4. `token_head`: `1024 × 256` (`shift = 9`)

Total: `1,600` output rows, `393,216` MACs per pass (`65,536 + 16,384 + 16,384 + 262,144 = 360,448` MACs), plus `+128` zero-point sign correction, half-up-away-from-zero power-of-2 shift, and `int16_t` clamp `[-32768, 32767]`.

- **Seed (`initial_program.c`):** Uses the E006/E035 23-byte/MAC `dot_row_mlt.s` inner loop + C correction + C requantize/clamp.
- **Bit-exactness gate:** `0/1,600` mismatches against Python `IntegerStage3Model._linear` reference (`K1IN.8xv`).

## Falsifiable Predictions

1. **Unrolling + `HL`/`DE` direct-pointer `MLT` + `SP` streaming (`pop` or `ld b,(hl)` / `ld a,(de)`):** Eliminating the 23-byte/MAC `(ix+0)`/`(iy+0)`/`ld hl,0` overhead will achieve **`>= 2.0×` speedup** over the 23-byte/MAC seed while remaining `0/1,600` bit-exact `[CEmu-ti84ce-os5.8.2]`.

## Four follow-up iterations from best_opus_iter8.c

Retain the evaluator, archived inputs, and all 1,600 output comparisons. Each
step starts from the fastest bit-exact candidate so far. The baseline is 10,330
median ticks. A step is falsified if it fails bit-exactness or fails to improve
on its immediate incumbent by at least one median tick.

1. Replace magnitude and sign restoration with direct signed rounding for
   negative accumulators.
2. Enter a straight-line shift sequence at the requested offset to remove the
   per-bit loop and counter.
3. Encode the negative base bias in the row accumulator initializer so the
   inner loop absorbs it without a separate addition.
4. Patch the shared activation operands once per column width per timed pass.

## Follow-up iterations 5–7

Start at 10,148 median ticks. Each candidate must match all 1,600 reference outputs
and improve the current best by at least one tick to be retained.

5. Keep the row counter in A across each row to remove two memory accesses.
6. Sum the unsigned activations during operand patching and share the resulting
   bias across layers of the same width.
7. Stream each weight pair with a 16-bit POP using the archive bank in MBASE.
   Keep the 24-bit stream available when a chunk crosses a 64 KiB bank.

## Follow-up iterations 8–10

Rebuild iteration 7 as a control. Use the existing four K1 archived matrices,
the same activation vector, one warm-up, and 31 timed passes per build.
Reject a variant for any mismatch with the host integer oracle or a median
improvement smaller than one tick against its immediate retained parent.

8. Patch and sum activation pairs in assembly for both column widths.
9. Expand signed row sums into 24-bit additive corrections at load time.
   Accumulate the undoubled dot product and remove one shift per output.
   Record the extra static RAM alongside the timing.
10. Patch the rounding constant into the row epilogue's load-immediate
    instruction once per layer to avoid reading it from memory on every row.
