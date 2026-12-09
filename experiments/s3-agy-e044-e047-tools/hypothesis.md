# s3-agy-e044-e047-tools hypothesis

- [v2] O41 will identify row-level mismatches between QAT outputs and the integer reference using exact row IDs and token/output equality; any mismatch must remain visible in the report.
- [v2] O42 will gate E044 unless QAT and integer accuracy differ by at least 3 of the 133 selection rows.
- [mine] F53 will compare paired candidate and v2 probe results by class and digit length and flag a drop of at least 2.0 percentage points. Its probe read path will use F52 principal `e047_audit`, and selection principals will be denied.
- [mine] F54 will trip only when selection accuracy rises and probe accuracy falls by at least 2.0 points; missing inputs will be unknown.

Falsifier: a synthetic exact-parity pair is reported as different, a 2/133 QAT/integer gap passes E044, a boundary 2.0-point probe drop is not flagged, or selection-up/probe-down at exactly 2.0 points fails to trip.

Feature mapping: O41 and O42 have no named entries/specs in `agent_state/ffn_observatory/FEATURES.json`; implement to the unified-plan descriptions. F53 matches F53 (wild-probe audit report) by name/spec; F54 has no named entry/spec in the feature registry. F52 exists and is used as the enforced probe access boundary.
