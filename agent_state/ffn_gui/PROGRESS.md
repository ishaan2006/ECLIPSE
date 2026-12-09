# FFN GUI progress (leader rewrites after every merge)
Integration branch: `integrate/ffn-gui` (leader worktree `soldierfish`). Orca run: run_bcfc0f6ee31e. Baseline D9 green.

| Lane | State | Last verified by leader |
|---|---|---|
| P0/P1 | committed | |
| A backend | MERGED (re-merged after D13 fix) | fast 1921 passed, ruff clean |
| B frontend shell | MERGED | make browser 17 passed (existing suite, no patch), viewer-check 0 |
| C run actions | MERGED; pages (home/runs/prompt_lab) + e2e still to do | checker: page surfaces only |
| D research I | MERGED incl. R52 guard_ids | checker blocking_problems=0 |
| G tests/security/parity | MERGED; e2e/visual skip until observatory.sh (F) merges | security+parity green; parity real-tree xfail until enforced |
| E research II | round 2 in progress | - |
| F setup/launcher | rerunning launcher tests against A | not merged |

Merged-tree evidence (integrate/ffn-gui): `make -C tests fast` -> 1921 passed, 14 skipped, 1 xfailed; ruff clean; viewer-check exit 0; browser 17 passed.
Next: E, F merge; C pages; wire router modulePath for all pages; fill COVERAGE gui_surface/test_id; FFN_GUI_PARITY_ENFORCE=1; Phase 3.
