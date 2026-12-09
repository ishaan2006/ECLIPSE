# E024 budget-constrained per-matrix kernel choice (P4-T11, G4 re-check)

Question: under the archive budget (3 MiB), can a per-matrix choice between the ternary LUT kernel and the INT8
zero-point MLT kernel beat the best fixed format that fits, on cycles per token of the Stage 2 student?

Status: P4-T11.1 done (host arithmetic). P4-T11.2 (per-shape CEmu timings) and P4-T11.3 (verdict) are open.

Reproduce: `.venv/bin/python experiments/E024_budget_constrained_kernel_choice/source/budget_constrained_kernel_choice_analysis.py experiments/E024_budget_constrained_kernel_choice/results.csv`

## P4-T11.2.1 reproduction (like-for-like 256 -> 640 pair)
1. `PYTHONPATH=$PWD .venv/bin/python experiments/E024_budget_constrained_kernel_choice/source/make_int8_row_scale_layer_appvars.py`
   (writes build/P4-T11.2.1/int8_row_scale; needs build/P5-T01.3.2).
2. `make -C calc/infer_int8_row_scale_layer` and `make -C calc/infer_stage2_ternary_ops` (emulator builds).
3. `PYTHONPATH=$PWD .venv/bin/python experiments/E024_budget_constrained_kernel_choice/source/measure_lut_and_int8_row_scale_layers_in_cemu.py`
   appends the rows to results.csv and writes raw/*.json.
Hypothesis: hypothesis_layer_pair_256x640.md (committed before the run).
