# Independent Reviewer Audit: Data Leakage & Split Integrity

- **Campaign ID:** `cat12_20261114_110715_1d28eb43`
- **Run ID:** `run_943dfcebad6c`
- **Auditor:** Independent Reviewer (`task_ffac8f615976`, `ctx_27941adcbe4e`)
- **Scope:** Training corpora, development selection splits, arithmetic unit evaluation sets, n-gram overlap, and probe leak containment.
- **Audit Date:** 2026-11-14

---

## 1. Executive Summary

This audit evaluated all datasets involved in the Category 1 & 2 campaign for train-test overlap, contamination, and prompt leakage. Evaluated assets:
1. `datasets/stage3_chat/train/chat_train_45tok.jsonl` (2,657 rows; SHA256 `9784477e39a28635037f8fb849fc0378076bdcf7a9a832efcd9b715cb40b556b`).
2. Held-out 133-row selection split derived via `split_selection_rows_out_of_training(examples, fraction=0.05, seed=20261112)`.
3. `datasets/stage3_chat/arithmetic/arith_unit_eval.jsonl` (150 rows).
4. `datasets/stage3_chat/eval/all_eval_45tok.jsonl` (45 rows) and constituent sub-evals (`calc_45tok.jsonl`, `general_45tok.jsonl`, `name_recall_45tok.jsonl`).

**Audit Verdict:** **PASS WITH NOTED HISTORICAL OVERLAPS.**
The primary development selection split (133 rows) has **0 verbatim prompt overlaps** with the remaining 2,524 training rows, and only 3.8% (5/133) shared 6-gram phrasing. However, the legacy evaluation files contain several known overlaps that all lanes must treat with care.

---

## 2. Empirical Overlap Findings

### 2.1 Development Selection Split vs Training Split
- Total raw rows in `chat_train_45tok.jsonl`: 2,657.
- Split partitioning: 2,524 training rows / 133 selection rows.
- **Verbatim prompt collisions:** **0** (0.0%).
- **6-gram prompt overlap:** 5 / 133 rows (3.8%). These overlaps consist exclusively of boilerplate conversational templates (e.g., `"what is the result of"`, `"can you help me calculate"`), with completely different operands and numerical values.

### 2.2 Historical Arithmetic Evaluation Set (`arith_unit_eval.jsonl`)
Comparing normalized user-prompt hashes against `chat_train_45tok.jsonl`:
- Total rows checked: 150 eval rows against 2,657 train rows.
- **Detected Collisions:** **1 collision** (0.67%):
  - `arith_unit_eval.jsonl` Row 98: `"what is 58 meters in centimeters"`
  - `chat_train_45tok.jsonl` Row 1638: `"what is 58 meters in centimeters"`
  - *Note:* The bot reply text differs in phrasing (train: `"<calc>58*100</calc>5800 centimeters."` vs eval: `"<calc>58*100</calc>5800 centimeters. That is the answer."`), but the numerical prompt and target are identical.

### 2.3 Legacy Eval Split (`eval/*_45tok.jsonl`)
- `calc_45tok.jsonl` (7 rows): **3 prompt collisions** with train rows 2570, 2577, and 2580:
  - Row 0: `"-17/5"` (Train row 2570)
  - Row 2 & 3: `"3 hours in minutes"` (Train row 2577)
  - Row 6: `"12*8"` (Train row 2580)
- `name_recall_45tok.jsonl` (18 rows): 0 prompt collisions.
- `general_45tok.jsonl` (20 rows): 0 prompt collisions.

---

## 3. Mandatory Protocol for Lanes

1. **Gate against Probe Overlap:** Any lane generating new probe variants or synthetic datasets (specifically Lane A: D002, D003, D004, D014, D017, D019; Lane H: T043, T044, T045) must run:
   ```bash
   PYTHONPATH=$PWD .venv/bin/python tools/probe_eval_overlap_check.py --probes <candidate_probes.jsonl>
   ```
   A returncode of `1` (overlap found) is an immediate blocking failure for that candidate dataset.
2. **Quarantine of Arithmetic Eval:** As mandated by `STAGE3_RUNBOOK.md` and `ORCA_CATEGORY_1_2_SWARM_PROMPT.md`, the 150-row arithmetic evaluation set is strictly quarantined for final milestone checks and must NOT be opened or tuned against during exploratory arm development.
3. **Paired Variant Correlation Guard:** When reporting metrics on paired or mutated inputs (e.g., D002 operand variations), lanes must report base-problem-level uncertainty and not artificially inflate N by treating perturbed variants of a single parent problem as independent samples.
