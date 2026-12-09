# E025 conclusions: archive capacity the emulator accepts (CEmu-standin-rom)

Result (results.csv, send-file archive only, one 1 s slice after each send):
- Name order: 53 files accepted, 2,075,120 bytes; refused at ECI331.8xv (55,808 bytes).
- Ascending size order: 54 files accepted, 1,557,724 bytes; refused at ECSW39.8xv.

Hypothesis (hypothesis.md) outcome:
- Prediction 1 (ascending order accepted, at least 2.7 MB): FALSIFIED. Refused at 1.56 MB.
- Prediction 2 (first refusal above 2.6 MB in ascending order): FALSIFIED.
- Prediction 3 (name-order refusal below 2.3 MB): HOLDS (2.08 MB).
- Falsification rule ("ascending order refused below 2.4 MB"): met. The capacity is far below the E001 figure of
  2,751,866 bytes free at launch (E001 measures free space, not what a sequence of loads can place).

Reading: the refusal depends on the order of loads and on file size, so the limit is not the total free space. The
likely cause is packing: an archived AppVar must sit inside one flash sector (the 65,512-byte per-AppVar limit points
that way), so large files waste the tail of a sector. This is a model, not a measurement of the sector rule. The next
experiment (P4-T11.5.1) must read the CEmu archive code or measure it with files of known size before any budget is set.

Consequences for the project (recorded in DECISIONS.md and STATE.md):
- The E024 archive budget (3 MiB) was wrong. The 31-matrix mix (3,142,728 payload bytes) is not loadable in CEmu.
  The G4 verdict "MET at estimate level" (pass 21) is INVALID until the mix is re-selected under the measured limit.
- The all-ternary student (1,342,164 payload bytes, S2FWD) loads, so the S2FWD results are not affected.
- The 2.75 MB figure in E001 is free space at launch and must not be used as a load budget.

Labels: all numbers are [CEmu-standin-rom]. No device numbers.
