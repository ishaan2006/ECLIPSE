# E028 conclusions

All measurements are `[CEmu-standin-rom]`, using Timer 2 at 32768 Hz. The profile binary passed the position-0 golden check (0 logit-hash mismatches, 0 token mismatches). It collected 31 timed position-0 forwards after one warm-up.

The measured median full forward took 3,843,077 32 kHz ticks (117.281 seconds). Requantization instrumentation consumed 256,921 ticks, 6.69% of the median full forward and 16.35% of the median mixed linear work. The hypothesis that it would consume at least 50% is falsified.

The largest exclusive phase was the tied output head. Detailed linear sub-phases (requantization, INT8 dot products and ternary kernel) partition linear work. `mlp_linear_group` and `attention_projection_group` are aggregate views of the same linear work and overlap those detail rows; do not sum the aggregate rows with detailed rows.

The uninstrumented remainder includes RoPE, KV quantization, residual additions, SwiGLU and timer bookkeeping. Category ratios are ratios of measured medians, not medians of per-sample ratios. The operation counters are timer ticks (one tick is 30.5 microseconds); they are not exact 48 MHz CPU cycle counts.
