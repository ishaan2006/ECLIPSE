# Governance repairs (FIXGOV): R86, R101, R104, R105 [host]

Scope: the four governance/monitor features that the 2026-11-13 ledger truth pass downgraded. Code lives in
`tools/ffn_observatory/research/{stop_advisor,prediction_scoreboard,a2_monitors,a2_budget}.py`; tests in
`tests/test_ffn_research_governance_repairs.py` plus the existing harness tests.

| ID | Rule enforced | Behaviour that fails if it breaks |
| --- | --- | --- |
| R101 | A prediction counts only if its `hypothesis.md` is committed, the committed bytes equal the scored bytes, and the hypothesis commit is a strict ancestor of the first commit that added its results. Otherwise status `unverified_commitment`, no observed value, excluded from hit rate. Every observed value links to its results file (`observed_artifact`: path, sha256, metric). NaN or inf observed values are `inconclusive`. | Uncommitted, edited-after-commit, committed-with-results and moved-after-results predictions are unverified; a `working-tree` literal is never a commit. |
| R104 | Monitors return `tripped` True, False or None. NaN, inf, booleans and absent values are None (unknown), never healthy. Each result carries `baseline`, `threshold`, `window`, `evidence`, `missing_inputs`. | Real zero is healthy; missing is unknown. |
| R105 | Wall-clock cap enforced in `start_experiment`; refusals counted, so `experiments_exceeded` is reachable. Unmeasured compute is None. CPU and GPU seconds are recorded separately. Nested jobs (`parent_job_id`) are excluded from totals; repeated `job_id` raises. Monetary cost is reported unknown. | Refused starts stop new work and keep committed totals. |
| R86 | `decide_next_round(advice, hard_stop)`: a `HardStop` always yields `stop`, whatever the advice. Advice reasons state the largest measured bucket drop. A round with no declared buckets has drop None. | Advice `continue` cannot override a declared hard stop. |

## Usage

    python -c "from pathlib import Path; from tools.ffn_observatory.research.prediction_scoreboard import load_experiment_scoreboard as f; print(f(Path('.'))['summary'])"

Notes: `load_experiment_scoreboard` runs read-only `git` commands in the repository root. A results file that is not
yet committed makes its predictions `unverified_commitment` until the results are committed.
