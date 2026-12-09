# Hypothesis for E003 (written BEFORE any build or run)

Question: how many CPU cycles does one read cost from RAM, VRAM and an archived AppVar, at 8-bit and 24-bit
widths, for a sequential walk and a strided walk, on the stand-in ROM ([CEmu-standin-rom])?

Predictions (falsification number in brackets). Costs are per access, after subtracting the loop baseline
that has the same loop shape and no memory read.

1. Sequential RAM 8-bit reads cost fewer cycles per access than strided RAM 8-bit reads
   [falsified if strided RAM cost per access <= sequential RAM cost per access].
2. The strided archive walk (stride 1009 bytes) costs at least 20 cycles per access more than the strided RAM walk
   at 8 bits [falsified if the difference is below 20 cycles]. Reason: a 32-byte flash line is refilled for almost
   every strided access (FACTS.md: cache miss about 197 cycles, MED confidence; the stand-in ROM may have no cache,
   which would falsify this).
3. The sequential archive walk at 8 bits costs no more than 2x the sequential RAM walk per access
   [falsified if archive sequential > 2 x RAM sequential].
4. 24-bit reads cost fewer cycles per byte than 8-bit reads in RAM (fewer load instructions per byte)
   [falsified if RAM 24-bit cost per byte >= RAM 8-bit cost per byte].

Stated before running; the numbers are not known yet. Any result that contradicts a prediction is reported as is.
