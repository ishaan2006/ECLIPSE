# E020 conclusions [CEmu-standin-rom]

Data: three independent CEmu runs, 31 timed forward passes each, position 31, 32 kHz timer ticks.
All three runs give a median of 515065 ticks (min 515065, max 515066). Median time per token is 15.72 s, which is
0.0636 tokens per second.

Hypothesis (hypothesis.md): 1.0 to 10.0 s per token, and 0.1 to 1.0 tokens per second. FALSIFIED on both counts. The
measured value is about 1.6 times the upper time bound and about 1.6 times below the lower tokens-per-second bound.
The stability prediction held: the spread between run medians is 0 percent, and the spread inside a run is one tick.

Why the prediction was wrong (not yet tested):
- The estimate used the MLP cost of about 690 CPU cycles per int8 multiply (E006). The LLAMAI forward pass also runs
  int64 arithmetic in RMSNorm, softmax, SiLU and the residual products, which is much slower on an eZ80 than the 8-bit
  and 24-bit paths of the MLP. This would explain part of the gap.
- The CPU clock during the run was not recorded. If it is below 48 MHz, the same tick count means fewer cycles. This is
  the first thing to check before any cycles-per-token claim.

What this means for the report:
- Only the seconds-per-token figure is recorded. Cycles per token are NOT reported, because the 48 MHz CPU timer wraps
  before a single forward pass finishes. Converting seconds to cycles needs a CPU clock calibration (open item).
- The number applies only to the stand-in ROM in CEmu. A device run (H010) is needed before any claim about the real
  calculator.
- Timer resolution is one tick (0.03 ms), so the measurement error is far below the run-to-run variation (zero here).

Open items:
1. Calibrate the CPU clock in CEmu with TIMER_CPU and TIMER_32K on the same code, then convert seconds to cycles.
2. Profile int64 operations in LLAMAI (RMSNorm, softmax, SiLU). Only after measurement, per SIMPLE_FIRST.
