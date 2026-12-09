# F87 dream trial runner hypothesis

Hypothesis [mine]: every candidate receives a reproducible 50-iteration trial from an identical deep copy of the same incumbent; top ceil(30%) by selection-loss improvement is retained, ties are stable, and failed trials are excluded.

Falsifier: an iteration count differs, initial fingerprints differ, results vary with input order, the incumbent changes, or selected candidates are not the deterministic top set.

Acceptance uses tiny synthetic state and injected fake trainers only; no model training is run.
