# E027 hypothesis: INT8/ternary mix under the 42-sector archive limit (committed before the selection run)

Question (P4-T11.5.2): with the archive limit from E026 (42 usable 64 KB sectors, one .8xv per sector span, send
order = name order), which INT8 matrices should the Stage 2 mix use, and what does the mix buy in cycles per token?

Inputs:
- Ticks per matrix shape: E024 medians (CEmu-standin-rom), LUT vs INT8 row-scale, 256x256 / 256x64 / 256x640 / 640x256.
- File sizes: .8xv size = payload + 76 bytes (measured for ECI000: 76). Ternary matrices keep their ECSW sizes
  from build/P5-T01.4. INT8 matrices use the row-chunking of compiler/pack_stage2_mixed_into_appvars.py (analytic sizes).
- Sector model: next-fit in name order, as in E026 analysis.py. All-ternary set (P5-T01.4, 54 files) needs 27 sectors.

Selection rule (SIMPLE_FIRST): greedy by measured ticks saved per extra byte, adding a matrix only if the set still
packs into 42 sectors. The all-ternary set (27 sectors) must stay loadable.

Predictions:
1. Extra sectors available: 42 - 27 = 15, about 983 KB of INT8 extra bytes before fragmentation. Ticks saved per extra
   byte are about 0.35 to 0.44 in all four shapes, so the greedy picks about 8 to 12 INT8 matrices (about 35 to 45 % of
   the 42 matrices).
2. Ticks ratio of the mix against the all-ternary LUT per-token sum: 0.78 to 0.86 (ESTIMATE, sum of isolated layer calls).
3. Send-only fit test in CEmu (send-file archive in name order, one 1 s slice each): every file of the chosen set is
   accepted, and the accepted count equals the file count.

Falsified if: the greedy set needs more than 42 sectors under the model (a bug), the fit test refuses any file, or the
ticks ratio falls outside 0.70 to 0.90.

Labels: ticks CEmu-standin-rom; per-token total ESTIMATE; fit test CEmu-standin-rom. No device numbers.
