# Stage 3 ongoing hygiene tools

All commands are read-only diagnostics. Run from the repository root with
`.venv/bin/python -m tools.ffn_observatory.research.hygiene_cli`.

| Tool | Catalog match | Spec note | Acceptance test |
|---|---|---|---|
| F98 DAG | R98 | Read `hypothesis.md` metadata or linked structured results; expose prerequisites, blocked-by links, gate records, cycles, missing prerequisites and evidence drift. Unstructured prose remains pending/manual. | `tests/test_s3_observatory_hygiene_tools.py` DAG tests |
| F101 scoreboard | R101 | Read `[prediction]` numeric point/range lines from hypotheses and observations from results JSON/CSV; keep misses, failures and inconclusive rows. Calibration is emitted only when probabilities exist. | `tests/test_s3_observatory_hygiene_tools.py` scoreboard tests |
| F102 stuck detector | R102 | Lowercase word-level unique token sets; retain numeric/provenance tokens; no stopwords removed. Compare against the previous three, strict `>0.7`; warn after two consecutive flagged experiments. Warning does not cancel work. | `tests/test_s3_observatory_jaccard_stuck.py` |
| F109 claim checker | R109 | On plan lines tagged `[v2]`, `[mine]`, or `[paper]`, report numeric tokens and linkable claim verification. Missing/unsupported evidence is `unlinked`, not an error. Result Markdown can resolve fraction denominator checks; CSV/JSON/JSONL use their structured counts. | `tests/test_s3_observatory_hygiene_tools.py` claim checker tests |
| O50 explain | R50 | Resolve exactly one stable `row_id`; show saved prompt/gold/output/verdict/class plus available margin split and patch result. Missing fields are explicit; never runs a patch or model. | `tests/test_s3_observatory_hygiene_tools.py` explain tests |

Commands: `dag --root PATH`, `scoreboard --root PATH`, `stuck --root PATH`,
`claims docs/STAGE3_UNIFIED_PLAN.md --root PATH`, and
`explain RECORDS.jsonl ROW_ID --max-characters N`.

Known data limitation: existing experiment results are heterogeneous. Parsers only consume declared CSV/JSON fields
or explicit metadata; they do not infer gates, prediction metrics, or numerical provenance from prose.
