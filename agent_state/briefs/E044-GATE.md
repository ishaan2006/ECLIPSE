# E044-GATE (plan section 4 E044; section 5b O41, O42)
Goal: gate only. Measure QAT-forward accuracy (teacher of the integer path not needed) vs the integer reference on the 133 selection rows. Skip the Dust polish unless the gap is at least 3 rows.
If there is no integer forward pass for the student on this branch, write experiments/E044_dust_polish/gate.md with status "blocked: no integer forward" and do NOT build the integer path (plan: build only if everything else is done). Use O42 (accuracy_gap) on the real data; do not invent numbers.
Acceptance: gate.md with [host] / [host-int] numbers or the blocked reason; make -C tests fast passes.
