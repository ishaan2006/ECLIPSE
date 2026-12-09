# E007 conclusions (low-bit rows, host)

- Two of the four predictions were falsified. INT4 lost 1.52 points against INT8 (predicted at most 1.0). Ternary with
  group 128 reached 95.82 % (predicted at least 96.0 %). Both are reported as they are.
- Binary is 3.48 points below ternary (predicted at least 2.0). Holds.
- The LUT kernel reproduces the direct ternary dot product on every test image (10000 images; the hypothesis text said
  1000, and the script checked all 10000, a stronger check).
- The INT8 control reproduces 98.01 %, and the float pretraining reproduces 97.48 %, so the four rows share a protocol.
- Limits: accuracy is a fake-quant float forward. The ternary per-group scales are not integer-exact; an integer
  reference for those rows would need the group scale in the requantization step (P4 design). Weight bytes are
  exact counts from the code widths, not measured flash sizes. No calculator cycles for these formats.
