# E024 P4-T11.4.4 conclusions (CEmu-standin-rom; per-token total is measured here, not an estimate)

Result (3 runs, runner emulated clock, 32 greedy tokens, raw/mixed_stage2_generation_runs.json):
- Correctness: 0 hash mismatches and 0 token mismatches at all 32 steps in every run.
- Time: 4,084,000 emulated ms for 32 tokens = 127,625 ms per token (identical in all three runs).
- Baseline S2FWD (E021): 136,750 ms per token. Whole-token ratio 0.933.
- Archive: 63 AppVars, 2,082,556 payload bytes, 42 sectors (model); loaded with 0 refusals.

Hypothesis outcome (hypothesis_whole_token_mix_32_tokens.md):
- Prediction 1 (ratio 0.79 to 0.89): FALSIFIED. The measured ratio is 0.933, above the range but inside the
  falsification bound (below 1.00). The E027 layer-call sum (0.843) overstated the gain: attention, norms, embedding,
  KV handling and logits are a fixed cost that the layer-call sum leaves out.
- Prediction 2 (bit-exact golden): HELD.
- Prediction 3 (archive loads, run completes): HELD.

Consequence for G4: the mix is 6.7 % faster per token than the all-ternary LUT format that fits the same archive limit.
This is the speed objective the gate asks for, measured in CEmu-standin-rom. The archive cost is 55 % more bytes.
