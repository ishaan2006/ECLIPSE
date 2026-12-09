# E021: Stage 2 ternary student, 32 greedy tokens from BOS on the calculator (CEmu-standin-rom)

Status: in progress (P5-T01.4.3).

Program: calc/infer_stage2_forward (S2FWD). Host reference: reference/stage2_ternary_llama_reference.py.
Golden: golden/stage2/manifest.json (golden_token_ids, golden_logits_fnv1a32_per_position for 32 steps).
AppVars: build/P5-T01.4 (53 weight, embedding, norm, rope, table AppVars from compiler/pack_stage2_ir_into_appvars.py,
plus S2GOLD from calc/infer_stage2_forward/make_stage2_generation_appvars.py).
Negative control AppVars: build/P5-T01.4.3-negative (one ternary code flipped in ECSW00).

## How to reproduce
    export PATH="$PWD/CEdev/bin:$PATH"; export PYTHONPATH=$PWD
    make -C calc/infer_stage2_forward
    .venv/bin/python calc/infer_stage2_forward/make_stage2_generation_appvars.py
    .venv/bin/python experiments/E021_stage2_ternary_inference/source/measure_stage2_generation_in_cemu.py

The script runs the positive set three times and the negative control once, through tools/run_calculator_program_in_cemu.py,
and writes results.csv, runs.json and summary.md (via analysis.py).

## Labels
Every number is [CEmu-standin-rom] (stand-in ROM, OS 5.3, not the human's OS 5.8.5 Python edition). Device numbers would
need the program on the device (P5-T01.5, human queue H011).
