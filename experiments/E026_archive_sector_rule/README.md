# E026 archive sector rule (CEmu-standin-rom)

Question: does TI-OS (in CEmu) refuse archived AppVars when a 64 KB sector is full, rather than when the total is full?
Status: done (pass 23). Hypothesis held in all predictions (conclusions.md).

Reproduce (repository root, needs CEdev/bin/convbin and eclipse_private/calculator.rom):

    PYTHONPATH=$PWD .venv/bin/python experiments/E026_archive_sector_rule/source/measure_archive_sector_rule_in_cemu.py
    PYTHONPATH=$PWD .venv/bin/python experiments/E026_archive_sector_rule/source/analysis.py

Outputs: results.csv (measurement), summary.md (analysis, including the E025 check and the 82-AppVar mix under the model).
Source reading: docs/cemu_archive_packing.md.
