# R1 runtime injection tokenization

Question: does runtime result injection incorrectly include the standalone leading-space token after `</calc>`?

The host runtime now removes token ID 929 only when it is the first encoded result token. The unit test verifies that injected `162` becomes `[985, 992, 983]`. The only model census run after this change was the injected-mode loop census on the fixed 133-row selection split.

Reproduce the unit test with `.venv/bin/pytest -q tests/test_stage3_runtime_injection.py`. Reproduce the post-change census with `.venv/bin/python train/run_r1_injected_loop_census.py`.

Status: runtime fix retained; the post-change injected-mode loop census is reported separately from E038–E041.
