# Hypothesis for E006 rung 2 (zero-point weights), written BEFORE any build or run of the rung

Question: is the zero-point rung (weights stored as uint8 = int8 + 128; per-layer sum(x) computed once; accumulator =
sum(u * x) - 128 * sum(x)) faster per MNIST inference than the plain C rung (MLPINF, rung 1), on [CEmu-standin-rom]?
Both rungs run the same 1000-image set and must stay bit-exact with the logits of the host reference.

Predictions (falsification number in brackets). Median cycles of one inference over 31 samples, rung 1 re-measured
in the same session as rung 2 (not compared with the older 14157630 number alone).

1. Rung 2 is bit-exact: 0 logit mismatches on the 100 golden images and on all 1000 images [falsified by any mismatch].
   This is arithmetic identity, so it is not a speed claim.
2. Rung 2 is at least 5 % faster per inference than rung 1 [falsified if the saving is below 5 % or rung 2 is slower].
   Reason: an unsigned 8x8 product should avoid the signed sign-extension path (E002 measured the signed mul8 at about
   416 cycles per operation). The extra sum(x) pass costs about 256 additions per layer, which is small.
3. The rung-2 saving is no more than 25 % [falsified if above 25 %; a larger drop would look too good and would be
   treated as a bug first, manual rule 4.3].

Assembly rung (MLT) has its own section below (written before the assembly ran).

## Rung 3 (hand-written eZ80 assembly with MLT), P3-T03.2, written BEFORE the assembly is run

Design (chosen so that no result depends on the unknown upper byte of a 24-bit register after MLT):
- C wrapper stores the row pointer, activation pointer and count in static variables; the assembly routine takes no
  arguments and returns its unsigned sum in static memory (avoids the stack-argument convention in the first draft).
- Inner loop per element: load weight into B, activation into C, `mlt bc` (BC = product in its low 16 bits), then
  `ld hl,0` and two 8-bit loads of the product into L and H (so the upper byte of HL is zero), then `add hl,de`
  (24-bit accumulator in DE), `ex de,hl`. The count runs in A (n and 255; 256 works via wrap-around).
- The zero-point arithmetic of rung 2 is kept: sum(u*x) - 128*sum(x), so the output must still match the reference.

Predictions (falsification number in brackets):
1. Rung 3 is bit-exact: 0 logit mismatches on the 100 golden and all 1000 images [falsified by any mismatch].
2. Rung 3 is between 4x and 10x faster per inference than rung 2 (13158190 cycles) [falsified below 4x or above 10x;
   above 3x would also trigger the "too good" check in manual rule 4.3, so an above-10x result is a bug until proven].
   Reason: rung 2 spends about 620 cycles per weight, about 416 of them in the 8-bit multiply call (E002). The MLT loop
   should cost roughly 60 to 120 cycles per weight.
3. Open, not tested by this rung: whether MLT leaves the upper byte of a 24-bit register defined. The design does not
   depend on it, so no claim is made.
