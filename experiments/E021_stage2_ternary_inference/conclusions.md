# E021 conclusions

All numbers are [CEmu-standin-rom] (stand-in ROM, OS 5.3). Device numbers do not exist yet (H011).

## Results
- Correctness (hypothesis 1, passed): three positive runs, 32 greedy steps from BOS. Every step's logits FNV-1a 32 and
  every token equal the host integer reference (golden/stage2/manifest.json). 0 hash mismatches, 0 token mismatches, all runs.
- Negative control (hypothesis 2, passed): one ternary code flipped in ECSW00 (layer 0 wq, row 0, input 0). The logits hash
  changes at 28 of 32 steps (first change at step 4). The token sequence does not change (0 token mismatches). So the hash
  check is sensitive; the token check is not sensitive to this particular flip. Step 0 is unchanged because with one key
  the softmax weight is always 65536, so q has no effect at position 0 (an explanation consistent with the data, not measured separately).
- Repeatability (hypothesis 5, passed): emulated time identical across the three positive runs (spread 0 %).
- Time (hypothesis 3, FALSIFIED): 4376 s emulated for 32 tokens, 136.75 s per token. The hypothesis allowed 6.7 to 133 s
  total (0.2 to 4 s per token). The program is about 35 times slower than the range I predicted. Hypothesis 4 (timer
  cross-check) cannot be evaluated; see the method correction below.

## Method correction (recorded after seeing data; the hypothesis text is unchanged)
- The first attempt read Timer 2 (CPU clock) for the total cycles. The counter wraps long before a 32-token run ends
  (a single token takes about 137 s of emulated time, and the timer's count repeats within seconds). The first numbers
  (3.85e9 "cycles", a 98 % gap to emulated time) were wrap artifacts, and were discarded.
- A 32 kHz tick timer was considered and rejected: its count also wraps (about 512 s per the header comment).
- The program now has no timer code; time comes from the runner's emulated clock (launch to finish, in ms).
  The runner gives emulated time, not cycles. Cycles per token are therefore not reported.
- The first E021 attempt also had a real bug: logits_hash_at_step was declared unsigned int, which is 24 bits on eZ80 in
  ADL mode, so the hash was truncated. Those hash mismatches were not a forward-pass error; the fix is in calc/infer_stage2_forward/src/main.c.

## What this means
- Stage 2 is bit-exact on the calculator (CEmu-standin-rom) for 32 greedy tokens.
- It is about 137 s per token in plain C with int64 arithmetic. That is far from the ~1 token/s target (P5 goal). The
  bottleneck is not measured yet. Likely candidates are the 64-bit software arithmetic in the LUT inner loop and the
  1024 x 256 logits loop (guess, not measured). Optimizing needs a measurement per manual section 4.4 first.
- Not yet on a device: P5-T01.5 (H011) is still open.
