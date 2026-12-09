# E010 measured kernel table (P4-T10): hypothesis, written before any build or run

Question: when every dense INT8 layer is timed with the three kernels (plain C, zero-point C, MLT assembly) in CEmu,
which kernel is fastest on each layer shape, and can a per-layer choice beat the best fixed kernel on the whole network?

Shapes: the 14 unique (inputs, outputs) layer shapes of the MNIST MLP (256x64, 64x64, 64x10) and of the five E009
held-out networks (256x16, 16x10, 256x32, 32x10, 256x40, 40x40, 40x10, 256x48, 48x24, 24x10, 64x32; 256x64 is shared).
Weights in archived AppVars (as in E006 and E009). Measurement label: CEmu-standin-rom. Protocol: 31 timed repetitions,
one untimed warm-up, overhead removed (eclipse_benchmark_protocol.h). A kernel's cycles count only after its outputs match
the host reference bit-exactly (FNV-1a 32 over the int32 accumulators of the whole layer).

Predictions (before measurement):

1. MLT assembly is the fastest of the three kernels on every one of the 14 shapes. Falsified if any shape has a faster
   plain or zero-point kernel.
2. The MLT speedup over plain C lies between 3.0 and 5.0 on every shape. E006 gave 4.44 on the MNIST network as a whole.
   Falsified if any shape falls outside that band.
3. The zero-point rung is within 0.9 to 1.1 of plain C on every shape (E006: 2.42 % faster on the MNIST network).
4. Therefore a per-layer selector picks MLT on all 14 shapes, ties the best fixed kernel, and cannot beat it.
   The G4 criterion "beats the best fixed format" stays UNMET. Falsified if a per-layer choice is faster in total on any
   network (then the criterion may be met for that network, and the margin is reported).

Falsifying numbers: any shape where prediction 1, 2 or 3 fails, as stated above.
