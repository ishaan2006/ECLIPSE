# X05 hypothesis: precision lost besides the clamp [host]

Same run as X01. Clamp loss = saturation_count (pre-clamp code above 255). Zero loss = quantization_zero_count (value
nonzero after the mask, quantized to code 0). Boundary count at the maximum = boundary_count minus zero_count (code 0 is
also a boundary in the adapter's definition; checked against the maximum stat).

Prediction: values quantized to zero (quantization_zero_count) outnumber values clamped at the top (saturation_count)
over the whole run, i.e. the dominant extra precision loss is underflow to zero, not the clamp.
Falsifying number: quantization_zero_count <= saturation_count.
