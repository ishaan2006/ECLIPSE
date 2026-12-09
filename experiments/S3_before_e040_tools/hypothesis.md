# S3 Before-E040 observatory tools hypothesis

- 2026-11-12 `[mine]`: The eight specified observatory diagnostics can be completed as read-only host tools over explicitly supplied records, token arrays, and checkpoint outputs, without opening the protected 150-row evaluation or consulting the probe split for selection.
- Falsifier: any acceptance test requires an eval/probe dataset read, any tool scores a row outside the fixed 133-row selection cohort for a selection-facing report, any applicable tool spec is absent, or a required acceptance test fails.
- Scope/order: O32, O33, O36, O35, O40, F80, F118, F119; match specs by name in `agent_state/ffn_observatory/FEATURES.json`, skip any missing spec as “no spec”, do not rebuild a verified tool.
- Acceptance: each tool has a dedicated test in `tests/` and a note under `docs/ffn_observatory/`; registration records implementation, test, evidence, and verified commit; all individual tests and `make -C tests fast` pass.
- Data boundary: use the fixed 133 selection rows only when row-level examples are needed; synthetic fixtures are permitted for acceptance. Probe split is monitor-only. Never read the 150-row eval. No training.
