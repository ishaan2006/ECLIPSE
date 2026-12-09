# Hypothesis for the E007 low-bit rows (INT4, ternary, binary, ternary LUT), written BEFORE the training run

Same MNIST 16x16 task, same architecture (256-64-64-10, no biases), same float pretraining (30 epochs, seed 0,
shared with the INT8 model), same QAT budget (10 epochs, same learning rate and seed), same uint8 hidden-activation
scales as P2-T02. Only the weight quantizer differs.

Quantizers (host, simple first):
- INT4: one symmetric scale per layer, codes clamp(round(w / s), -7, 7), s = max|w| / 7.
- ternary: groups of 128 inputs (64 for the last layer's 64 inputs), scale s = mean|w| in the group, codes
  clamp(round(w / s), -1, +1).
- binary: one scale per output row, s = mean|w| over the row, codes sign(w) with 0 mapped to +1.

Predictions (falsification number in brackets). Test accuracy on the 10000 MNIST 16x16 test images, host fake-quant
forward (float arithmetic on the quantized values), not an integer reference:

1. INT4 test accuracy is within 1.0 point of the INT8 QAT model (98.01 %) [falsified if below 97.01 %].
2. Ternary (group 128, absmean) test accuracy is at least 96.0 % [falsified if below 96.0 %].
3. Binary test accuracy is at least 2.0 points below the ternary model [falsified if the gap is below 2.0 points].
4. The ternary LUT kernel (subset-sum tables over groups of 4 inputs, reference/ternary_lut_subset_sum_reference.py)
   gives exactly the same layer-1 accumulators as the direct ternary dot product on all 1000 test images
   [falsified by any mismatch]. This is an exactness claim for the kernel, not an accuracy claim.

Cycles are NOT measured for these rows (no calculator kernel exists for INT4 or binary). They are reported as
"not measured" in results.csv. Weight bytes are exact counts from the code widths.
