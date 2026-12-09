# FFN Observatory state coverage

Machine-readable catalog: `state_transitions.json` (47 transitions cataloged, each with its guard, durable side effect,
retry rule, recovery, and test exercising it). This document summarizes state coverage for the complete Stage 3 FFN Observatory. Fault injection is deterministic
(hooks at transaction boundaries, iterator boundaries, and network/server boundaries), not timing-based.

## Covered in this release
- **Run**: running -> completed | aborted (KeyboardInterrupt) | failed (any other exception) | interrupted (dead writer, reconciled on inspect, verify, or restart). Terminal states refuse new batches (tested). Abort and failure keep committed batches. Restarts link to parent run.
- **Observation batch**: idle -> collecting -> (validated -> committed) | (aborted). Sink failure returns the session to idle and propagates. Duplicate begin, record-before-routing, duplicate emission, missing emission, and nonfinite-on-eligible-row are rejected.
- **Batch commit**: BEGIN IMMEDIATE -> COMMIT | ROLLBACK. Duplicate identical payload -> duplicate_ignored; conflicting payload -> BatchConflictError. Injected failure before commit and between bank merges leaves no partial state.
- **Bank capability semantics**: fixed at first commit; later mismatch in stage capabilities or quantization raises.
- **Observer attachment**: attach -> active -> detach; double attach refused; detach runs after a forward exception and the batch is discarded.
- **Input & Provenance**: declared -> accepted; undeclared, malformed, duplicate ID, bad token, over-length, empty file, unknown config key -> rejected before any run directory is created.
- **Storage**: schema version match required; read-only open rejects writes; existing run directory is never overwritten.
- **Hypothesis**: absent, uncommitted, changed, committed-matching (tested in temporary Git repository).
- **Statistical gates & paired gates**: pass, fail, pending (unscored rows), error (mismatched rows or modes). Missing records report unknown (not 0); empty scored rows report rate null.
- **Checkpoint**: training wrapper accepted; embedded architecture mismatch refused.
- **Export & Bundles**: failed write leaves neither output nor temp file; investigation bundles preserve aligned comparisons, reject symlinks, and report missing assets.
- **Verification**: read-only invariant checks; violations reported, never repaired.
- **Split access guard (R52)**: unauthorized -> SplitAccessDenied across CLI, API, export, viewer, indirect joins, and retries.
- **Row history (R118)**: renamed files preserve content-addressed row identity; unauthorized joins on protected rows are refused.
- **Playback & Browser viewer (F09, I01)**: idle -> playing -> paused -> scrubbing. Client frame requests bounded by cache limit (32 frames); sequence cancellation prevents out-of-order stale frame displays.
- **Selection reuse counter (R56)**: new decisions increment append-only tamper-evident ledger; cached redisplays leave decision count unchanged.
- **CEmu full-model timing (R111)**: real CEmu execution in headless autotester records cycle counts under OS 5.3 stand-in ROM `[CEmu-standin-rom]`; unattributed overhead explicit.
- **Replay parity (R113)**: byte-exact match between host-int and CEmu traces; planted synthetic mismatches localised to exact layer, token index, and numeric delta.

## Outstanding gaps
None. All 145 requirements in `FEATURES.json` are verified or legally audited.
