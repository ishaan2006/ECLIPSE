# FFN Observatory integration log

Branch `task/FFN-observatory` in worktree `.worktrees/ffn-observatory`, based on `b3a1a1d`.

## Integration checks
- Repository fast gate `make -C tests fast`: exit 0, 342 passed, 26 deselected (final run, see VALIDATION.md).
- Existing Stage 3 tests (`tests/test_stage3_*.py`) run as part of the fast gate. They import `train/stage3_model.py`,
  which changed. They pass with the observer attributes present.
- Conflicts: none. The shared file `train/stage3_model.py` was edited once, by this branch only.

## Environment repairs (not committed)
- Worktree symlinks to ignored local assets: `.venv`, `third_party`, `datasets`, `eclipse_private`, `CEdev`, `build`.
  Without them, `make -C tests fast` fails at collection (`No module named 'model'`) and for three P5 tests that need
  `build/P5-T01.1`. These are environment setup, not code changes.

## Outstanding mismatches
- `tests/` and `reference/` integration with the research modules is none yet; research gates are standalone.
- `F04` (legacy ExpertMLP) and `F05` (Stage 2) instrumentation are absent by design; recorded as not_started.

## Session 2 (audit repair)
- Commits on `task/FFN-observatory`: 8023de8 (code: runner, storage, verifier, CLI, export, validation script,
  preparation script, regression tests). This commit (ledger and quickstart) follows it.
- Checks at 8023de8: FFN suite 71 passed; `make -C tests fast` exit 0 (354 passed, 26 deselected); ruff clean.
- Trained-checkpoint runs were made on the working tree before commit 8023de8 (manifest git revision a58d73b, dirty=true).
  The code in 8023de8 is the code that ran. A rerun from a clean tree is an optional follow-up.
- No conflicts; no change to `train/stage3_model.py` in this session.
