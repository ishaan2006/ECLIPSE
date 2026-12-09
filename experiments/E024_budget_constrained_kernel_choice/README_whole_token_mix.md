# P4-T11.4.4: whole-token run of the E027 mix (CEmu-standin-rom)

Reproduce (repository root, after `make -C calc/infer_stage2_mixed_forward` and the AppVar set in build/P4-T11.5.3):

    PATH="$PWD/CEdev/bin:$PATH" PYTHONPATH=$PWD .venv/bin/python experiments/E024_budget_constrained_kernel_choice/source/measure_mixed_stage2_generation_in_cemu.py

Hypothesis: hypothesis_whole_token_mix_32_tokens.md. Outcome: conclusions_whole_token_mix.md.
Rows appended to results.csv (variant mixed_int8_18_matrices_S2MIX). Raw runs: raw/mixed_stage2_generation_runs.json.
Work directories (RAM dumps) are kept outside the repo, under build/E024_mixed_work/.
