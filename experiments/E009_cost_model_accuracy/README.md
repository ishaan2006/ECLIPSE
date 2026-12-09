# E009: cost model accuracy on held-out dense INT8 networks

Status: DONE (2026-11-10). Label: CEmu-standin-rom (cycles), model (predictions). Not device numbers.

Question and predictions: hypothesis.md (committed before any build or run).

Reproduce (from the repository root, with CEdev/bin on PATH and eclipse_private/calculator.rom present):
```
.venv/bin/python experiments/E009_cost_model_accuracy/source/make_held_out_networks_and_golden_vectors.py
.venv/bin/python experiments/E009_cost_model_accuracy/source/build_and_run_held_out_networks_in_cemu.py
.venv/bin/python experiments/E009_cost_model_accuracy/analysis.py
```
- The generator writes build/E009/<network>/ (IR, compiled header, ECLWGT, MLPGOU golden logits). The test images and
  labels come from build/P2-T04 (MLPI1..4, MLPLBL), so no new dataset is needed.
- The runner rebuilds calc/eclipse_compiled_dense_int8 (COMPMLP) once per network. Afterwards the default build must be
  restored (`rm -rf obj bin` and `make`), because the MNIST emulator test uses bin/COMPMLP.8xp.
- COMPMLP now times one inference with the shared protocol (cmp_inf1_* entries). The MNIST results are unchanged.

Results: results.csv, summary.md, figures/predicted_vs_measured.png. Conclusions: conclusions.md. Raw: raw/<network>.json.
