# Section 5b build queue log (claude/STAGE3_UNIFIED_PLAN.md)

Mapping: O# = R# (R01 to R50), F# = R# (R51 to R125). Branch: `task/S3-5b-observatory` (feature branch, not main).
Identity: Ishaan Dixit <62216777+ishaan2006@users.noreply.github.com>. No attribution lines.
Rule: each tool's acceptance test is written first. A tool that fails its test is not used for any decision.

| # | Item | Status | Commit | Test result | Notes |
|---|---|---|---|---|---|
| 1 | O3 per-position labels (R03) | acceptance test passes (10/10) | 8a2d0db | `pytest tests/test_s3_observatory_positions.py` | Deleted-generated-token case not implemented: teacher-forced input has no deletion operation. No CLI yet. Labels only; no model run. |
| 2 | O2 auto failure classifier (R02) | acceptance test passes (17/17) | see below | `pytest tests/test_s3_observatory_classify.py` | `unknown` is reachable only through the range-error path: if values differ, one of the earlier rules must fire. No manual-override record yet. Classifies strings; does not extract expressions from model text. |

Acceptance-test corrections made before/while implementing (for audit):
- Span expectation for a leading space marker corrected to separate `space` and `other` spans, before any implementation existed.
- Correctness and margins require an explicit reference (gold) answer. The teacher-forced target is recorded but is not treated as a reference. Two tests that assumed otherwise now pass the reference explicitly. This is a semantic clarification, not a loosened gate.
| 3 | O1 failure browser (R01) | acceptance test passes (11/11) | see below | `pytest tests/test_s3_observatory_failure_browser.py` | Browses saved rows only. Stored verdicts are shown, never recomputed. No saved selection-row records exist in the repo, so it has NOT been run on real rows (needs input). Final-eval rows refused unless O47 authorizes them. |
| 4 | O46 paired gate calculator (R46) | acceptance test passes (6/6 CLI); library tests 11/11 | see below | `pytest tests/test_s3_observatory_paired_gate_cli.py`, `tests/test_ffn_observatory_research_governance.py` | Library tests were written alongside the code in session 1, not before it; the CLI tests were written first. Exit codes: 0 pass, 1 fail, 3 pending, 2 invalid. Missing final checks keep the overall status pending. |
| 5 | O47 eval lockout ledger (R47) | acceptance test passes (11/11) | see below | `pytest tests/test_s3_observatory_eval_ledger.py` | Lease identity is per checkpoint content: a checkpoint cannot be re-frozen under a changed suite. Concurrency test: 6 processes, exactly one reservation granted. Recovery does not check the owner process is dead. No CLI; no eval row is read. The single final read has NOT been performed. |
| 6 | O48 hypothesis stamping (R48) | acceptance test passes (7/7) | see below | `pytest tests/test_s3_observatory_hypothesis_cli.py` | Accepts only a committed hypothesis whose bytes match its blob and whose headings cover planned change, prediction, kill criterion, baseline, split and decode mode. Stamp written once. Not yet called by any experiment command. |
| 7 | F51 probe split builder (R51) | STOPPED: needs input | - | - | The spec gate requires an overlap check against the 150-row eval. Reading the eval is barred except for the single O47 final read. A decision is needed (see report). |
| 8 | O1 selection baseline records (plan 5b, approved) | reproduced 76/133 on both decode paths | b2e58e4 (hypothesis 6262303) | `tests/test_s3_observatory_selection_baseline.py` (6 passed); run on MPS | Measurement only: 133 selection rows, no eval rows, no training. Per-row verdicts agree across modes (133/133). Reply text differs after </calc> by design (result injection). The 76 is the no-injection path; the shipped (injection) path also gives 76. |
| 9 | F51 probe split (plan 5b, option 1) | candidate built; NOT frozen; owner eval-overlap check pending | 75cad2d | `tests/test_s3_observatory_probe_overlap.py` (9 passed) | 200 probes; 0 overlap with training (all user turns) and the 133 selection rows; digit lengths 34/34/34/34/34/30. Owner runs `tools/probe_eval_overlap_check.py --probes experiments/F51_probe_split/candidate_v1/candidate_probes.jsonl`. Freeze only at 0. The 150-row eval was not read. |
| 10 | F52 split access guard (plan 5b) | acceptance test passes (10/10) | 0012b31 | `tests/test_s3_observatory_split_access.py` | Default deny; probe readable only by monitors and E047, only when frozen; final eval never readable through the guard; attempts logged without row text; revocation on next call. |
| 11 | O26 oracle-copy ceiling (R26) | acceptance test passes (11/11); diagnostic run on 133 selection rows | see below | `tests/test_s3_observatory_oracle_copy.py` | Positional literal substitution; operators and structure stay model-driven. Selection rows: identity 76/133, oracle 117/133. Remaining after oracle: operator_direction 10, syntax 2, no_expression 2, copy_plus_structure 1, unscored 1. Diagnostic only; not deployable; the historical 130/150 is not used. |
| 12 | O25 constrained decoding simulator (R25) | acceptance test passes (8/8); NOT run on rows | see below | `tests/test_s3_observatory_constrained_decoding.py` | Simulator only. The effectiveness run is the E039 experiment and needs your confirmation. Empty allowed set = logged fallback (spec R25). Allowed set comes from prompt numbers and explicit constants, never gold. |

Item 2 (O2) corrections, for audit:
- The first fuzz oracle conflated evaluator range errors with syntax errors. The evaluator reports literal length and
  division by zero before a later syntax error, so a range error does not establish syntactic validity. The oracle was
  replaced by a grammar-only oracle: literals shortened to seven digits, "/" and "%" replaced by "*", and the
  value-range check disabled during the call. The parser was not changed to match the oracle.

Item 3 (O1) correction, for audit: an expected deletion index in the test was wrong (the deleted "4" in "123 + 456" is
index 6, not 4). The implementation was right; the expectation was fixed.

Item 4 (O46) note: the library tests predate the queue (session 1). The CLI acceptance test was written before the CLI.
The new CLI test file had two of its own bugs corrected (a metrics file written with the outcome helper, and indexing a
path object); one expectation was changed from "pass" to "pending" for a selection pass with missing final checks,
matching the plan's rule that missing checks are never acceptance.

Item 5 (O47) note: an acceptance test was written first. The lease key is the content hash; a checkpoint registered
under one metadata set is refused under another (CandidateFrozenError), so a changed suite cannot re-open a lease.

Items 8 to 12 notes:
- O1: the record check showed the two modes agree on every row's verdict; the reply text differs after </calc> because the
  injection path inserts the runtime result. Reproduction 76/133 on MPS, both paths. Stamped before the run (O48).
- F51: the overlap script was given an acceptance test in which the eval marker sits in the bot reply, not in the compared
  prompt. A first version put the marker inside the prompt, which made the fixture wrong, not the script; corrected.
- O26: the first summary labelled syntax-invalid model outputs as "unscored"; corrected to "syntax" (test added).
- O25: an empty allowed set first passed through as a constrained step (operators are always allowed). The spec says it
  is a fallback, so the implementation was changed and the test kept.

## F51 freeze (owner check result received)
- Owner output: probes_checked=200 eval_rows_compared=150 overlapping_probes=0 probe_indices= (empty).
- Frozen at experiments/F51_probe_split/frozen_v1/ from candidate_v1 (committed 75cad2d, unchanged).
- Frozen file SHA-256: ba80e19ffddd51e5442e5dc39c48e0df4723e512ecdcb7aa6c176d7e3c1624b7 (200 rows).
- The F52 registry recomputes this hash on every read; a changed file is refused as "not frozen".
- Readable by monitors and the E047 audit only. Selection search is refused.
- E039 does not read the probe. Nothing has been run on it.

## Session decisions (Stage 3 loop message, after the freeze)
- The loop message supersedes the earlier stop at the E039 result. The message approves D1 and D2 and training runs.
- Budget: at most 12 experiments and 10 hours; hard rules unchanged (150-row eval locked; F51 probe only for monitors
  and E047; no weights committed; commits in Ishaan Dixit's name only).
- E039 hypothesis committed at fe7aea1 and stamped (experiments/E039_constrained_calc_decoding_plan_v3/stamp.json).
- The E039 acceptance test was rewritten before the run: the first version had a meaningless assertion, which was removed.

## E039 as specified (experiments/E039_spec_constants_v3)
- Hypothesis committed and stamped before the run (stamp commit at the hypothesis commit). Shipped mode, plan constant set.
- Result [host]: 111/133 correct vs 76/133 baseline. b = 35 (gains), c = 0 (losses), net +35.
- O46 gate: PASS. One-sided exact sign test p = 2.9e-11 (threshold < 0.1). Result file gate_result.json.
- Prediction (100 to 110): MISSED by one row (111). The O26 oracle ceiling (117) was respected.
- Fallback rate to unconstrained decoding: 0 of 994 span decisions (alarm threshold 5 percent: not tripped).
- Class A rows fixed: 29 of 39 class A rows. Rows moved into classes B or D: 4.
- Spot check by hand: winning rows (for example sel003 33+46 = 79; sel005 -455%30 = -5; sel006 756/61 = 12) match gold.
- Run 1 (empty constants) was a deviation and is kept, not the E039 result.
- Overfit monitor: pending the probe run (experiments/monitor_probe_E039/).

## Scorer bug found by the hygiene fuzzer (not yet fixed)
- reference/stage3_calc_evaluator.py returns ERR for valid expressions with trailing whitespace (for example "0 ") and
  accepts non-ASCII digits (for example Arabic-Indic digits, which evaluate as values).
- Impact check on saved records (O1 shipped and raw, E039 specified, E039 run 1): 0 of 533 expressions have whitespace at
  the edges or non-ASCII characters. No recorded result is changed by this bug.
- Not fixed in this turn: the scorer is shared with the calculator golden vectors, and fixing it changes what counts as
  correct. Recommendation: fix with its own commit and tests, then re-run the golden vectors before any new result.

## Plan example correction (E040b bucket weights)
- The plan's worked example lists weights [0.37 x5, 0.87, 4.93] for errors [0,0,0,0,1,0,3,0]. That list has 7 entries for
  8 buckets. Six buckets have zero errors, so the correct list is six weights of about 0.366, then 0.867 and 4.93.
  Check: 6 x 0.366 + 0.867 + 4.93 = 8, so the mean is 1. The tests in train/e040_weights.py use the corrected list.
- The E040a/E040b branch (12831f0) passes 25 tests. The commit did not skip any repository hook (no custom hooks exist).

## Replay quota decision (E042)
- Two workers read the quota oppositely. Decision: follow the research plan, which defines the round as 30% failing-bucket rows
  and 70% replay of the current mix (docs/STAGE3_RESEARCH_PLAN.md lines 187 and 310). Replay rows must be at least
  ceil(0.70 n); failure-bucket rows are at most the remainder.
- The dreaming/mixture branch (88a6491) already follows this rule. The first dreaming branch (c13c71e, round_ledger.py) inverts it
  and has been sent back for correction.

## E039 monitors (probe split, monitor principal through the F52 guard) [host]
- Probe baseline (shipped, unconstrained): 9/200 correct (4.5 percent). E039 constrained shipped: 42/200 (21.0 percent).
- Overfit monitor: selection +26.3 points, probe +16.5 points. Not tripped (probe did not fall).
- Fallback rate 0 of 994 span decisions (not tripped).
- Caveat: the probe is much harder than the selection rows (4.5 percent baseline), so the probe baseline should be checked
  before it is used as a reference for any class claim.
- Drift guard (45-token and story losses, syntax rate) was not run in this session: it needs the loss evaluators on the
  monitor path. It is still pending.
