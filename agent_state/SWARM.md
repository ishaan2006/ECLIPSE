# SWARM (live table, orchestrator-maintained)

Integration branch: `task/S3-5b-observatory`. Plan: `docs/STAGE3_UNIFIED_PLAN.md`. Workers branch from the integration branch and are named `s3-<task>`.

| Worker | Worktree | Task (plan ref) | Status | Last commit | Notes |
|---|---|---|---|---|---|
| s3-e039-drift-guard | /Users/ishaandixit/orca/workspaces/TIG1/s3-e039-drift-guard (codex handle structured-agent-session-codex_3740e34d) | E039 verdict: drift guard (plan 5 A2 Drift) | running (brief journaled) | - | 45-token <= 3.858, story <= 4.239, syntax >= 98% |
| s3-e039a-probe-baseline | /Users/ishaandixit/orca/workspaces/TIG1/s3-e039a-probe-baseline (codex handle structured-agent-session-codex_6e512782) | E039a: probe baseline root cause (4.5%) + scorer fix | running (brief journaled) | - | probe read-only for selection |
| s3-before-e039-tools | /Users/ishaandixit/orca/workspaces/TIG1/s3-before-e039-tools (codex handle structured-agent-session-codex_6b7d9a5a) | Before-E039 tools (plan 5b) | running (brief journaled) | - | O26, O25, O1, O3, O2, O46, O47, O48, F52 |
| s3-before-e040-tools | /Users/ishaandixit/orca/workspaces/TIG1/s3-before-e040-tools (codex handle structured-agent-session-codex_b8c09d83) | Before-E040 tools (plan 5b) | running (brief journaled) | - | O32, O33, O36, O35, O40, F80, F118, F119 |

| s3-dreaming-set-tools | /Users/ishaandixit/orca/workspaces/TIG1/s3-dreaming-set-tools | Dreaming set before E042 (plan 5b) | running (brief journaled) | - | O8, F88, F83, F87, F84, F86, F125, F63, O38 |
| s3-hygiene-tools-2 | /Users/ishaandixit/orca/workspaces/TIG1/s3-hygiene-tools-2 (name suffixed: an older s3-hygiene-tools worktree exists) | Ongoing hygiene (plan 5b, A2 F102) | running (brief journaled) | - | F98, F101, F109, O50, F102 |

| s3-d2-copy-head-tools | /Users/ishaandixit/orca/workspaces/TIG1/s3-d2-copy-head-tools (claude) | D2 tools and D2/D1 drafts, no run (plan 4 D1, D2) | running (brief journaled) | - | F65, F66, O14, D1 probe script |
| s3-e040-e041b-tools | /Users/ishaandixit/orca/workspaces/TIG1/s3-e040-e041b-tools (codex) | E040 arms, E041b, E045 tools (plan 4, 5b) | running (brief journaled) | - | O74, O75, F76, F78, F77, F79, F68, F69, F67 |
| s3-e043-mixture-tools | /Users/ishaandixit/orca/workspaces/TIG1/s3-e043-mixture-tools (claude) | E043 mixture and soup tools, no run (plan 4 E043) | running (brief journaled) | - | O39, F89-F93 |
| s3-a2-harness-and-drafts | /Users/ishaandixit/orca/workspaces/TIG1/s3-a2-harness-and-drafts (codex) | A2 monitors, meter, verification runner; hypothesis DRAFTS (plan 5 A2, 4) | running (brief journaled) | - | F104, F105, F110, hypothesis drafts |

| s3-agy-e039-stepper | /Users/ishaandixit/orca/workspaces/TIG1/s3-agy-e039-stepper (codex, rerouted from antigravity) | F57 stepper, F58 fallback browser (plan 5b) | running (codex, brief journaled after reroute) | - | |
| s3-agy-e041-e046-tools | /Users/ishaandixit/orca/workspaces/TIG1/s3-agy-e041-e046-tools (codex, rerouted from antigravity) | F70, F71 (E041), F72 offline ceiling (E046) | running (codex, brief journaled after reroute) | - | |
| s3-agy-e044-e047-tools | /Users/ishaandixit/orca/workspaces/TIG1/s3-agy-e044-e047-tools (codex, rerouted from antigravity) | O41, O42 (E044 gate), F53, F54 (E047) | running (codex, brief journaled after reroute) | - | |
| s3-agy-rprime-tools | /Users/ishaandixit/orca/workspaces/TIG1/s3-agy-rprime-tools (codex, rerouted from antigravity) | F96 injection parity (R1') | running (codex, brief journaled after reroute) | - | |
| s3-agy-drafts-e044-e047 | /Users/ishaandixit/orca/workspaces/TIG1/s3-agy-drafts-e044-e047 (codex, rerouted from antigravity) | DRAFT hypotheses E044, E045, E046, E047, R1' | running (codex, brief journaled after reroute) | - | |

Base for all workers: commit a88ee8a (= task/S3-5b-observatory ff02569 + plan copy and orchestrator files). Merged to integration branch: none yet.
Not yet run (tools are being built now; runs wait for their gates): D1, D2, E045, E040a-d, E041b, E042 rounds, E043, E044 (skip unless gap >= 3 rows), E046 (gated), E047, R1'.
Gate: `make -C tests fast` on the merged tree, plus ruff, after every merge.

QUEUE_IDLE: R1P-ANALYSIS (claude worker, s3-r1p-analysis) finished and is marked done. Its only successor, R1P-RUN, is still "waiting" (not "ready"), and two GPU slots are already claimed (E040A-RUN and E040B-RUN, needs_gpu 1 each; gpu_training_slots = 2), so it was not spawned. Also open for a human decision before R1P-RUN trains: the R1 fix on main strips token 929 at runtime and measures 7/133 loops, while the v2 shipped injection with 929 measured 0/133 (see experiments/R1prime_run/analysis.md section 3).
