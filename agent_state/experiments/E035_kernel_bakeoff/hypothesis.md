# E035 matrix/reference hypothesis

[host] Hypothesis: the fixed-seed 256x256 ternary matrix with exactly 32 active weights in each row will produce 256 signed-int32 reference outputs with no overflow, and each of the four lookup representations can reconstruct the same outputs. Falsifier: any input/matrix dimension mismatch, reference sum outside signed 32-bit, or arm output mismatch. The timing kill criterion is 3x over the existing INT8 MLT kernel; no speed claim is made before CEmu measurement.
