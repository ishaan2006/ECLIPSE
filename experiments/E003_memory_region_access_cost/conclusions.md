# E003 conclusions ([CEmu-standin-rom] only)

## Verdict on each pre-registered prediction (hypothesis.md)

1. Sequential RAM 8-bit cheaper than strided RAM 8-bit (54 vs 126 cycles per access).
   **Numerically supported, but confounded.** The strided kernel also has a wrap compare and an offset add, so the
   gap is partly code shape, not memory. Not a clean memory result.
2. Strided archive 8-bit costs at least 20 cycles more than strided RAM (131.07 vs 126.07: +5).
   **Falsified.** The threshold was 20. The 197-cycle flash-miss figure from FACTS.md (MED) did not appear.
   Likely reason: the stand-in ROM (OS 5.3, not a Python edition) has no rev-M flash cache, so the archive is read at
   near-RAM cost. This is a statement about this ROM, not about the Python edition, which has the cache.
3. Sequential archive 8-bit at most 2x RAM sequential (59 vs 54).
   **Supported.** Ratio 1.09.
4. 24-bit RAM costs fewer cycles per byte than 8-bit RAM (2.00/3 = 0.67 vs 54 per byte).
   **Numerically supported, but confounded.** The 24-bit sequential read loop is tighter (`ld hl,(iy)`, `lea iy,iy+3`),
   while the baseline shares one index-only loop for both widths, so the subtraction does not isolate the load for
   each width. The 2-cycle figure is not a physical latency.

## What is clean

- **Archive minus RAM for the SAME kernel code** (same loop, only the base pointer changes) is a clean region effect:
  8-bit +5 cycles per access (sequential and strided), 24-bit +15 cycles per access (sequential and strided).
  It is independent of size (small and large agree to 0.01 cycles).
- **RAM and VRAM are identical in every configuration** (all 16 pairs equal to the cycle). In CEmu's timing model
  these two regions cost the same. This is a property of the emulator, not evidence about the hardware.

## Caveats

- Baselines are not instruction-matched to the read kernels (see the assembly check below). Per-access values from
  "read minus baseline" carry that error. The clean comparison is the archive-minus-RAM difference above.
- Process notes (the first builds were invalid): (a) the first build folded the sequential baseline into a closed
  form (base_24_seq_L = 1480 cycles for 10000 iterations); (b) an 8-bit baseline with a `(uint8_t)` cast cost more than
  the 8-bit read; (c) the strided 24-bit walk indexed `index * 3`, which is a multiply library call (about 380 cycles,
  close to the E002 multiply cost), so it was replaced with a byte-offset walk. Only the final build is reported.
- The 8-bit backend crash ("unable to legalize G_ADD s9") forced 24-bit `unsigned int` accumulators. This matches E002.
- Generated code was checked (`obj/lto.s`): the 8-bit sequential loop is a real byte load per iteration with push/pop
  address moves; the 24-bit loop is a real 24-bit load. Nothing folded.
- Run-to-run spread was zero over three runs, so the emulator is deterministic here. That shows repeatability in
  CEmu only, not device variance.
- The result block gives medians only; min and max in results.csv are across the three runs, not across the 31 samples.

## What this does and does not say about the human's calculator

Nothing about the TI-84 Plus CE Python on OS 5.8.5 yet. The Python edition has a flash cache (FACTS.md, MED), so the
archive cost there may be higher than on this stand-in ROM. P1-T05 (device) is the test.
