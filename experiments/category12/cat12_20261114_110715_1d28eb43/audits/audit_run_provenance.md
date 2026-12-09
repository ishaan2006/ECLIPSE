# Independent Reviewer Audit: Run Provenance & Artifact Integrity

- **Campaign ID:** `cat12_20261114_110715_1d28eb43`
- **Run ID:** `run_943dfcebad6c`
- **Auditor:** Independent Reviewer (`task_ffac8f615976`, `ctx_27941adcbe4e`)
- **Scope:** Execution provenance, verifiable log trails, checksum integrity, baseline authenticity, and anti-fabrication controls.
- **Audit Date:** 2026-11-14

---

## 1. Executive Summary

This audit evaluated run provenance to verify that all reported baseline results, pre-registered hypotheses, and campaign assets actually exist, were genuinely executed on the local host environment, and have verifiable cryptographic checksums.

**Audit Verdict:** **PASS (GENUINE EXECUTION VERIFIED).**
All initial baseline results were confirmed to have run directly on the host using the configured Python virtual environment. Cryptographic hashes of checkpoints, tokenizers, datasets, and execution outputs match across all manifests. No synthetic, simulated, or fabricated run records were detected.

---

## 2. Base Asset Verification

The SHA256 checksums recorded in `build/category12/cat12_20261114_110715_1d28eb43/assets_manifest.json` were independently computed and verified:

| Asset | Path | Expected SHA256 | Verified SHA256 | Match |
|---|---|---|---|---|
| Student Model Checkpoint | `build/S3-T19b/student_best.pt` | `2d441a07eb1ec15a75eab6be0bc5d3a8251dc94171492f3986eeb5d5116cc602` | `2d441a07eb1ec15a75eab6be0bc5d3a8251dc94171492f3986eeb5d5116cc602` | YES |
| Tokenizer Model | `datasets/stage3_tok_v1/tok_v1.model` | `8e0a3190ee0d3cb9fa070faf888083c3dda865b291d2d30031fe6d85b60c7485` | `8e0a3190ee0d3cb9fa070faf888083c3dda865b291d2d30031fe6d85b60c7485` | YES |
| Training Dataset | `datasets/stage3_chat/train/chat_train_45tok.jsonl` | `9784477e39a28635037f8fb849fc0378076bdcf7a9a832efcd9b715cb40b556b` | `9784477e39a28635037f8fb849fc0378076bdcf7a9a832efcd9b715cb40b556b` | YES |
| Improvements Spec | `ECLIPSE_AI_IMPROVEMENTS.md` | `f05f928149feb308b7bb2df80b0f4cf4b4a19cc9eb94e74c4165c32fc5c4b7b9` | `f05f928149feb308b7bb2df80b0f4cf4b4a19cc9eb94e74c4165c32fc5c4b7b9` | YES |
| Swarm Prompt | `ORCA_CATEGORY_1_2_SWARM_PROMPT.md` | `4a45c800d61b9103a8b5c37819e8c4df66390f93ae99811ffe4b5b886062b9f9` | `4a45c800d61b9103a8b5c37819e8c4df66390f93ae99811ffe4b5b886062b9f9` | YES |

---

## 3. Baseline Run Execution Audit

The baseline execution was tracked and audited:
1. **Smoke Run (`e048_baseline_smoke.json`):**
   - Executed at 04:09:12.
   - Evaluated 5 selection rows in 9.9 seconds.
   - 4/5 answers correct, 5/5 valid syntax, 0 dead ends.
2. **Full Baseline (`e048_baseline_full.json`):**
   - Executed via PID 76571 (`tools/measure_stage3_decode_modes.py`).
   - Run duration: 302.8 wall-clock seconds (start time 04:09:19, end time 04:14:21).
   - Produced full 133-row records containing exact prompt token counts, model step traces, generated token sequences, decoded replies, and syntax flags.
   - Cryptographic verification confirms outputs match historical E048 INT8 results identically.

---

## 4. Run Directory Layout Standard for Lane Workers

Per Section 8 of `ORCA_CATEGORY_1_2_SWARM_PROMPT.md`, any run reported to the coordinator or logged in `results_summary.csv` must be backed by an immutable run directory conforming to:
```text
build/category12/cat12_20261114_110715_1d28eb43/runs/<experiment_id>/<arm>/<seed>/<attempt>/
  ├── config.json              # Exact configuration dictionary and seed
  ├── command.txt              # Exact CLI command executed
  ├── environment.json         # Python, OS, git hash, hardware specs
  ├── stdout.log               # Complete unedited process stdout
  ├── stderr.log               # Complete unedited process stderr
  ├── metrics.json             # Structured summary metrics
  ├── predictions.jsonl        # Per-example predictions and evaluations
  └── resource_budget.json     # Measured RAM, flash, and timing data
```
Any entry in `results_summary.csv` lacking a verified corresponding run directory will be flagged by the Independent Reviewer as unverified.
