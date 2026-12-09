# Hypothesis for E005 (written BEFORE any app build or run)

Question: does the same int8 layer kernel (E004, BENCHLAY) cost the same cycles when built as a normal RAM program
(.8xp) and as a toolchain flash App (.8ek, APPLICATION=YES, executes in place from flash), on the stand-in ROM
([CEmu-standin-rom])?

Predictions (falsification number in brackets). Full-layer cycles, median of 31 samples, overhead subtracted.

1. The App build and the program build give the same layer time with RAM-resident weights within 5%
   [falsified if the difference is 5% or more]. Reason: the code is identical C; only the code location differs.
   The code loop is small enough to stay in the flash cache.
2. The App build's archived-weight penalty matches the program build's penalty within 1000 cycles
   [falsified if the two penalties differ by more than 1000 cycles]. Reason: the weight reads take the same path.
3. The App build produces the same output checksum as the program build (3151802368) [falsified if not].

Feasibility question (answered first, not a prediction): can the stand-in ROM install and launch a .8ek App through
the emulator with the autotester's send-file? If not, the emulator half is recorded as blocked with the exact error,
and the device half stays abandoned (ECLIPSE_AGENT.md section 2: no device installers).
