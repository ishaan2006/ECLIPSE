# E015: ternary packing, 5 trits per byte vs 2-bit slots

Status: DONE (2026-11-10). Label: host-CPU (byte counts and round trips only; no timing).

Reproduce:
```
.venv/bin/python experiments/E015_ternary_packing/source/measure_ternary_packing_bytes_and_round_trips.py
```
Input: build/E016/none/student.pt (the E016 winner, produced by train/train_stage2_ternary_student.py).
Packings: reference/ternary_packing.py. Hypothesis: hypothesis.md (committed before the run). Results: results.csv,
raw/per_matrix.csv. Conclusions: conclusions.md.
