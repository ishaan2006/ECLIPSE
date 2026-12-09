# E028: S2MIX per-operation profile

Question: what shares of one position-0 S2MIX forward pass are spent in embedding, normalization, attention, mixed linear layers, requantization, and output head?

Source label: `[CEmu-standin-rom]` for all emulator timings. The stand-in ROM is OS 5.3, not the owner's calculator.

Build the experiment-only instrumented variant with CEdev v15.0:

```sh
.venv/bin/python experiments/E028_s2mix_operation_profile/source/build_profile.py
```

The instrumented program warms once, then performs 31 independent BOS/position-0 forwards. Timer 2 runs at 32768 Hz; `timer_GetSafe(2, TIMER_UP)` samples a monotonic timer without resetting it inside nested regions. The counters report medians, minima, maxima and inclusive IQR in 32 kHz ticks. `req_*` includes int8 input preparation and the I8 row correction/scale pass, plus input quantization for ternary matrices. `mlp_*` and `proj_*` are aggregate subdivisions of `linear_*` work; they overlap with the detailed `req_*`, `i8dot_*`, and `t3kern_*` timing rows. These are hierarchical values and must not be summed together.

The reference archive set is the E027 set in `build/P4-T11.5.3/`. `S2GOLD` checks the position-0 logits and token. `source/run_profile.py` performs one CEmu run.

The hypothesis was committed as `a7c9079` before the run. The source and harness were committed as `e886d3a` while the already-started CEmu run was still executing; the running binary was built from the same `profile_main.c` bytes recorded by that commit (SHA-256 in `configuration.json`). No source changes occurred between build and measurement.
