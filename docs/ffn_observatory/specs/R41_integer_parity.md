# R41 stage-level integer parity and R42 provenance-gated accuracy gap [host]

Implementation: `tools/ffn_observatory/research/integer_parity.py` (library) and
`tools/ffn_observatory/research/integer_parity_cli.py` (CLI). Acceptance tests:
`tests/test_ffn_research_integer_parity.py` and the O42 case in `tests/test_s3_agy_e044_e047_tools.py`.
Labels: the QAT side is `[host]`, the integer side is `[host-int]`. Nothing here is `[device]`.

## Inputs

Each side is a JSONL file. Line 1 is a header:

```json
{"record_type": "run_header", "schema": "ffn_integer_parity_side_v1", "side": "qat", "label": "[host]", "provenance": null}
```

The integer side label is `[host-int]`. The header `side` and `label` are checked on read.

R41 stage plan (`ffn_stage_plan_v1`): ordered stages. Each stage has `stage_name`, `op_name`, and `comparison`:

- `exact_integer`: values must be integers; compared exactly.
- `float_tolerance`: needs `absolute_tolerance` (finite, >= 0) and a non-empty `justification`.
- optional `semantic_difference_id` from the registry (`relu_squared_expert_signed_square`,
  `quantize_before_top_k`). A mismatch there is `semantic_mismatch`, not a bug.

R41 capture record, one per (row_id, token_index, stage_name) on each side:

```json
{"record_type": "stage_capture", "row_id": "r1", "token_index": 0, "stage_name": "qkv_projection",
 "status": "captured", "values": [3, -2], "shape": [2], "unit": "int8_code", "scale": null,
 "rounding": "round_half_away", "accumulator_bits": 24, "mask": null, "router_decision": null, "origin": "model"}
```

or `{"status": "unavailable", "unavailable_reason": "...", "values": null}`. A missing capture counts as
`unavailable` (`not_emitted`).

R42 outcome record: `{"record_type": "outcome", "row_id": "s001", "correct": true, "mode": "greedy"}`.
`correct: null` means unavailable, and blocks the gap.

## Rules

- Null is never zero. A `null` element, or a captured stage with null values, is refused. An unavailable
  stage never compares equal to a value.
- Earliest divergence: the first mismatching cell in position order (order of first appearance in the QAT
  file), then plan stage order. `unavailable_cells_before_earliest_divergence_in_its_row` says whether
  the localisation is certain within its row.
- Status is `diverged` if any cell mismatches, else `unavailable` if any cell is unavailable, else `matched`.
  `global_parity_claim` is true only for `matched`. Final outputs are never input to the stage report.
- `compare_outputs` reports final-output agreement only, with `global_parity_claim: false`.
- R42 `accuracy_gap` returns `status: "blocked"` with reasons and no counts unless both sides carry a complete
  provenance block: `runner_kind`, `execution_path`, `runner_name`, `runner_git_commit` (7-40 lowercase hex), and
  `tokenizer_sha256`, `grammar_sha256`, `runtime_injection_sha256`, `evaluator_sha256` (64 lowercase hex).
  The integer side must be `end_to_end_integer_runner` / `end_to_end_integer`. The QAT side must be
  `end_to_end_qat_runner` / `end_to_end_qat`. The four digests must agree across sides.
- Paired counts: `both_correct`, `qat_only_correct`, `integer_only_correct`, `both_wrong`. The signed gap is
  `qat_correct - integer_correct`. E044 runs when the signed gap is >= 3. A negative gap of -3 skips.
- Uncertainty: exact two-sided McNemar p-value on the discordant pairs, and an approximate Wald 95% interval
  for the paired difference. The interval is approximate; the McNemar p-value is exact.

## Interface for the end-to-end integer runner (task INTGAP)

The runner writes a `run_header` whose `provenance` passes `provenance_problems(...)` with
`runner_kind="end_to_end_integer_runner"` and `execution_path="end_to_end_integer"`, and writes
`outcome` records with `correct` set from the same evaluator as the QAT side. It must not emit any
`[device]` label. Primitive integer operators are not a runner.

## Commands

```sh
.venv/bin/python -m tools.ffn_observatory.research.integer_parity_cli stage --plan plan.json --qat qat.jsonl --integer int.jsonl
.venv/bin/python -m tools.ffn_observatory.research.integer_parity_cli gap --qat qat.jsonl --integer int.jsonl --expected-rows 133
.venv/bin/python -m tools.ffn_observatory.research.integer_parity_cli final-output --qat qat.jsonl --integer int.jsonl
```

Exit codes: `stage` 0 matched / 1 diverged / 2 unavailable; `gap` 0 complete / 2 blocked; `final-output` 0 agreement / 1 disagreement.

## Limitations

- No end-to-end integer runner exists yet, so `gap` is blocked for every real run until INTGAP lands.
- The two semantic-difference registry entries name the difference only; their exact semantics are not
  encoded here and come from the runner's own documentation.
- Only synthetic fixtures are tested. No protected split or final evaluation file is read.
