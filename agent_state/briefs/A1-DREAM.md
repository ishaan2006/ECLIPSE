# A1-DREAM (plan section 5 A1)
Goal: dream pass over agent_state/ (STATE.md, FACTS.md only). Probe with rule-based questions; diagnose with buried / scattered / redundant / noisy. NEVER delete: demote (move to a "Demoted" section with reason). At most 3 rounds. STATE.md at most 200 lines.
Also append to agent_state/RUN_LOG.md the 3-line summary for E039 (verdict keep; selection 111/133 b=35 c=0; drift guard pass; overfit not tripped; incumbent 111/133 on selection), and note in FACTS.md the probe baseline 9/200 root-cause result (experiments/monitor_probe_E039/root_cause.md) and the 150-row eval read by the drift guard for syntax (flag as a lockout concern).
Acceptance: STATE.md <= 200 lines; RUN_LOG and FACTS updated; no file deleted; make -C tests fast passes.
