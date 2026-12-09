# E004 conclusions ([CEmu-standin-rom])

All four pre-registered predictions held (hypothesis.md).

1. VRAM weights cost exactly what RAM weights cost (0 cycles difference, 9628266 per layer). Holds (threshold 2 %).
2. Archived weights cost 81920 cycles more per layer: 0.85 % of the RAM time. Holds (threshold 5 %).
3. The archive penalty equals 5 cycles per weight x 16384 weights exactly (ratio 1.000 against the E003 prediction,
   allowed band 0.5 to 1.5). Holds.
4. The output checksum is identical for all three placements and all runs (3151802368) and equals the host oracle.

What this means on the stand-in ROM: a dense layer is compute-bound (about 588 cycles per weight, most of it the
8-bit multiply call from E002), so where the weights sit changes the layer time by less than 1 %. The E003
per-access penalty of archived flash is small compared with the multiply.

Limits (do not overstate):
- One layer shape (256 x 64), one kernel (plain C), one ROM (stand-in, OS 5.3). A faster kernel (zero-point trick,
  assembly, P3-T03) would reduce the compute share and could make the archive penalty a larger fraction. Re-check there.
- The E003 flash cache model (2-way, 32-byte lines, MED confidence) was not exercised by this sequential walk: every
  byte is read once in order, so the cache hit rate is high. A strided or random weight order could show a bigger penalty.
- The real Python-edition calculator (OS 5.8.5) may differ in flash timing. Device run not possible now.
- The VRAM copy overwrites the display buffer; the program does not draw, so the copy does not affect the timing.
