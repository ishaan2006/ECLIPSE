# Scope refusal checks [host-int]

`think_harder_pre_decision` checks explicit knowledge and unsupported-request
phrases before math forcing. A string result is a complete reply: the runtime
encodes it within the reply cap, reserves `<end>`, and executes no tool call.
Question words alone, missing digits, supported math, and follow-ups do not
trigger these checks. The tests cover last-user-turn isolation and reply caps.

Reproduce (repository root):

```sh
PYTHONPATH=. .venv/bin/python experiments/S3_think_harder_openevolve/evaluator.py experiments/S3_think_harder_openevolve/best_program.py
PYTHONPATH=. .venv/bin/python experiments/S3_think_harder_openevolve/evaluator.py reference/stage3_think_harder.py
.venv/bin/pytest -q tests/test_stage3_think_harder.py tests/test_stage3_tool_runtime.py
make -C tests fast
```

The initial requested baseline is recorded in baseline.json. The first evaluation
after the scope-only implementation measured overall_feasible 0.9429386590584878,
translation_exact 0.9819277108433735, false_refusals 0, and oos_other 40/40 (baseline
33/40). Concurrent edits then changed both reference/stage3_think_harder.py and
best_program.py, including unrelated math, missing-input and chat rules. Intermediate
results after.json, audit.json, and concurrent_candidate_after.json include those
edits and regressions; they are not scope-only ablations.

The latest measured checkout, final_checkout.json, has overall_feasible
0.9671897289586305, translation_exact 0.9979919678714859, and false_refusals 0.
These scores include concurrent edits and cannot be attributed solely to scope
checks. Re-running best_program.py after its concurrent changes will not reproduce
the original baseline. Source files remain uncommitted to preserve the other
writer's changes; scope_checks.patch records the isolated scope matcher additions.

All 20 factual prompts route to a refusal; all 37 focused tests pass. **The locked
fact_question score remains 0/20.** Its gold rows have behavior=chat,
answer_required=true and require named factual answers. A refusal is therefore
incorrect under the locked rubric. The hypothesis of increasing that metric via
refusal is falsified by the scoring contract; neither gold nor scoring was changed.
A separate refusal-coverage check verifies the requested behavior honestly.

The initial sandbox fast run failed on socket permission and existing fixture
errors. The escalated rerun had 2463 passes and 28 fixture errors because
build/ffn_gui_tests/security_run_root/f11-stage3-fixture already existed.
That generated fixture was preserved under a timestamped backup name for the
checkpoint rerun. See fast_checkpoint.log for the final complete-suite outcome.
