# F118 per-row history ledger

**Spec:** [`FFN_OBSERVATORY.md`, R118](../architecture/FFN_OBSERVATORY.md#r118-per-row-history-ledger)  
**Implementation:** `tools/ffn_observatory/research/row_history.py`  
**Acceptance:** `tests/test_s3_f118_row_history.py`

Parses immutable row/checkpoint/mode verdict records, keeps unscored distinct from wrong, refuses duplicate writes, and creates a canonical ledger independent of input order. `[host]`

Selection-facing rows are the fixed 133-row cohort. The utility operates only on supplied JSONL records and does not load protected splits; acceptance uses synthetic records.
