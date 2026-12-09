# X05 conclusions [host]

Hypothesis (quantized-to-zero outnumbers clamped) was WRONG. quantization_zero_count is 0; saturation_count is 1,058,062.
Boundary count 8,585,887, of which code 0 is 7,527,744 and code 255 is 1,058,143. Selected top-32 values never round to
0, so no precision is lost to underflow. The other loss is the top-32 cut itself (X04: 72.80% of pre-mask nonzero pairs).
The magnitude of the overshoot above 255 is not measured.
