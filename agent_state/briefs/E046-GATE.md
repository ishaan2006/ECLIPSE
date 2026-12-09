# E046-GATE (plan section 4 E046; section 7)
Gate: run E046 only if D2 finds no copy head or E041b fails. Otherwise write gate.md saying skipped with the reason. If it runs: F72 offline keyed-memory ceiling and a cycle estimate from compiler/estimate_kernel_cycles.py labelled [ESTIMATE]. Build the kernel only if the estimated class-A gain is >= 5 rows AND the cycle estimate fits the A3 budget. Never claim a device number.
Acceptance: gate.md with the decision and evidence; make -C tests fast passes. needs_gpu=0.
