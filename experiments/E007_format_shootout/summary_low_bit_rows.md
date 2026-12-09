# E007 low-bit rows summary ([host], not CEmu, no cycles measured)

Float model (shared pretraining, 30 epochs): 97.48 % test accuracy.
Accuracy = host fake-quant forward on 10000 MNIST 16x16 test images after 10 QAT epochs (not an integer reference).

| format | bits per weight | weight bytes | test accuracy (%) | prediction (hypothesis.md) | verdict |
| --- | --- | --- | --- | --- | --- |
| INT8 per layer (control) | 8 | 21120 | 98.01 | reproduces 98.01 % of P2-T02 | control |
| INT4 per layer | 4 | 10560 | 96.49 | within 1.0 point of INT8 (98.01 %), i.e. at least 97.01 % | FALSIFIED |
| ternary, group 128 | 2 | 5280 | 95.82 | at least 96.0 % | FALSIFIED (short by 0.18) |
| binary, per row | 1 | 2640 | 92.34 | at least 2.0 points below ternary | holds |
| ternary LUT (group 4) | 2 | 5280 | same codes as ternary | 0 mismatching images on layer 1 of all 10000 test images | holds (0 mismatches) |
