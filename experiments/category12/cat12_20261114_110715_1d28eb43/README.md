# ECLIPSE Effort Category 1 & 2 Experimental Campaign

- **Campaign ID:** `cat12_20261114_110715_1d28eb43`
- **Start Time (UTC):** 2026-11-14T11:07:15Z
- **Scope:** Exactly 51 unique experiments across effort categories 1 (8 IDs) and 2 (43 IDs).
- **Orchestration:** Orca supervised workers across Lanes A through K, Platform Owner, and Independent Reviewer.
- **Resource Admission:** Strict atomic queuing gating heavy MPS training/evaluation to 1 process and timed CEmu to 1 process.

## Lane Breakdown

| Lane | Name | Experiments | Count |
|---|---|---|---|
| A | Input/generalization discovery | D002, D003, D004, D014, D017, D019 | 6 |
| B | Integer state/search/cache discovery | D005, D006, D007, D015, D016 | 5 |
| C | Capacity and architecture | D001, D009, D018, T007, T008, T009, T019 | 7 |
| D | Lightweight engines and knowledge | D011, D012, D013, T076, T077 | 5 |
| E | Weight storage and installation | T001, T003, T006, T070 | 4 |
| F | Tokenizer and attention | T025, T027, T061, T063 | 4 |
| G | Training objectives and distillation | T034, T035, T036, T038, T039, T040, T041, T042 | 8 |
| H | Training distribution | T043, T044, T045 | 3 |
| I | Numeric services | T046, T047, T048, T049, T050, T051 | 6 |
| J | Termination and repetition | T059, T060 | 2 |
| K | Nonlinearity tables | T074 | 1 |

## Artifacts & Directories

- Manifest: [`campaign_manifest.json`](campaign_manifest.json)
- Hypotheses: `hypotheses/<id>.md` (51 pre-registered documents)
- Summaries: `summaries/<id>.md`
- Results CSV: [`results_summary.csv`](results_summary.csv)
- Execution Root: `build/category12/cat12_20261114_110715_1d28eb43/`
