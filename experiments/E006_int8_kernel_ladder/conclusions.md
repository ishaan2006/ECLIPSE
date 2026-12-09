# E006 conclusions ([CEmu-standin-rom], rungs 1 to 3)

1. Bit-exactness holds for all three rungs: each gives the same 1000 logits as the host (hash 1676068399).
2. Rung 2 (zero point) is 2.42 % faster than rung 1 (13158190 vs 13485088 cycles per inference). The prediction of 5 %
   was FALSIFIED. The cause is not measured. The likely reason is that the 8-bit multiply is a library call in both rungs.
3. Rung 3 (MLT assembly) is 4.44 x faster than rung 2 (2961364 cycles per inference). The prediction band of 4 x to
   10 x holds. Above 3 x, so the "too good" rule applied: bit-exact on 1000 images, a negative control that fails
   as it should, and the cost change is explained by removing the multiply library call.
4. Rung 1 moved 4.8 % from the original P2-T04 measurement (14157630) when the dot product was moved into a helper.
   Same arithmetic, different generated code. Any rung comparison must use baselines from the same source.
5. Open: whether MLT's upper byte is defined on the device (not tested here). Device runs need the physical calculator.
6. Rung 4 (evolved kernels, OpenEvolve) is P4-T03 and needs a free local model or an explicit budget (manual 2.7).
