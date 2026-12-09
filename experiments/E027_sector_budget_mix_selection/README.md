# E027 mix selection under the 42-sector archive limit (P4-T11.5.2)

Question: which INT8 matrices fit the archive limit measured in E026, and what do they cost in ticks per token?
Status: done (pass 23). Hypothesis in hypothesis.md; outcome in conclusions.md.

Reproduce (repository root; needs build/P5-T01.4, build/P4-T11.4.2 and E024 results):

    PYTHONPATH=$PWD .venv/bin/python experiments/E027_sector_budget_mix_selection/source/select_mix_under_sector_budget.py
    PYTHONPATH=$PWD PATH="$PWD/CEdev/bin:$PATH" .venv/bin/python experiments/E027_sector_budget_mix_selection/source/pack_selected_set_and_send_only_fit_test.py
    PYTHONPATH=$PWD:$PWD/train .venv/bin/python experiments/E024_budget_constrained_kernel_choice/source/mix_quality_check_on_host.py experiments/E027_sector_budget_mix_selection/selection.json experiments/E027_sector_budget_mix_selection/quality_check_on_host.json

Outputs: selection.json (chosen set, sectors, ticks), results.csv (send-only fit test), quality_check_on_host.json (host-CPU).
Labels: ticks and fit test CEmu-standin-rom; per-token total ESTIMATE; quality host-CPU.
