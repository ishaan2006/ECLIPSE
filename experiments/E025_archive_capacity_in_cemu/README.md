# E025 archive capacity the emulator accepts

Question: which AppVar loads does CEmu accept for the E024 mix, and does the limit come from total size or from packing?
Status: done (pass 22). Hypothesis falsified in two of three predictions (conclusions.md).

Reproduce (repository root, needs build/P4-T11.4.2 from compiler/pack_stage2_mixed_into_appvars.py):
    PYTHONPATH=$PWD .venv/bin/python experiments/E025_archive_capacity_in_cemu/source/measure_archive_capacity_in_cemu.py
Writes results.csv. Labels: CEmu-standin-rom.
