# E023: ternary LUT layer vs INT8 zero-point MLT layer (same codes, same activations)

Status: done on CEmu-standin-rom. Labels: [CEmu-standin-rom] for every number. Device runs are not part of this
experiment.

Question: on one 256 -> 640 ternary layer, how do the subset-sum LUT kernel and the INT8 zero-point MLT kernel
compare in one whole-layer time?

Reproduce (from the repository root, with .venv active and CEmu headless built):
1. `experiments/E023_ternary_lut_vs_int8_cycles/source/make_same_layer_appvars.py` writes build/P6-T02.1
   (needs build/P5-T01.3.2 from `calc/infer_stage2_ternary_ops`).
2. `make -C calc/infer_stage2_ternary_ops` builds bin/S2LUTOP.8xp; `make -C calc/infer_zero_point_mlt_layer` builds
   bin/ZPMLT.8xp.
3. `PYTHONPATH=$PWD .venv/bin/python experiments/E023_ternary_lut_vs_int8_cycles/source/measure_lut_and_mlt_layers_in_cemu.py`
   writes results.csv and raw/*.json.
4. `.venv/bin/python experiments/E023_ternary_lut_vs_int8_cycles/analysis.py` writes summary.md and the figure.

Files: hypothesis.md (committed before the rerun), results.csv, summary.md, conclusions.md, raw/ (one JSON per program).
