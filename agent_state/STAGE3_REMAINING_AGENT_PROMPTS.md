# Stage 3 remaining task prompts

Use one prompt per isolated worker. Workers must follow `AGENTS.md`, `docs/STAGE3_CONTEXT.md`, `docs/STAGE3_RUNBOOK.md`, and the specified task's acceptance criteria. Work only in `~/TIG1`; never push; never commit datasets, checkpoints, ROMs, toolchains, or generated data. Label host/emulator/device evidence exactly. Never claim device results without a physical calculator. Return the branch/commit, files changed, verification commands/results, and blockers. Do not change another task's status or merge to `main`.

## S3-T20.1 — Integer parameter and operation export contract

Implement the first child of S3-T20. Inspect the frozen S3-T17 winner and S3-T19 checkpoint formats, `train/stage3_model.py`, `reference/stage3_integer_ops.py`, and `ECLIPSE_AGENT.md` sections 9.4–9.5. Define deterministic integer formats for the actual checkpoint tensors/linear layers. Write hand-vector and round-trip tests before implementation. Keep calculations integer-only at runtime; host floats may only precompute tables. Document accumulator bounds, tie rules, rounding, and failures. Verify with focused host tests. Do not use or modify held-out arithmetic evaluation data.

## S3-T20.2 — Full-model integer greedy reference

Implement the second child of S3-T20 after T20.1. Build a deterministic integer-only reference for the frozen Stage 3 architecture, including all configured sequence mixers, routed experts/top-32 tie rules, head, and copy operator. Use fixed prompts from already approved golden material. Add hand-computed tests for any newly implemented operation. Compare only against the matching frozen QAT checkpoint and report `[host-int]` versus `[host]`; do not call this calculator output. Keep the implementation small and fail loudly for unsupported config/tensor shapes.

## S3-T20.3 — Stage 3 IR and golden vectors

Implement the final child of S3-T20 after T20.2. Extend the existing exporter/validator to write ECLIPSE IR and fixed-prompt golden token and logit-hash files under `golden/stage3/`. Evaluate readable greedy output and bot-token loss against the same QAT checkpoint; acceptance requires integer loss within 5%. Run focused tests and `make -C tests fast`. Record every model path and evidence label. Never commit checkpoint/model/data files.

## S3-T21 — Pack AppVars

After S3-T20 is done, extend the packer for the selected Stage 3 IR: weights, shift scales, head, and tables. Enforce the 65,512-byte per-AppVar bound, one 64KB sector per AppVar, and 42-sector archive budget using `tools/archive_sector_model.py`. Verify unpack round-trip and hashes. Record mapping in `docs/calculator_variable_names.md`. Build `.8xv` only in ignored `build/`; never commit it. Run focused tests and fast suite.

## S3-T22 — Calculator inference program

After dependencies S3-T09, T10, T11, T15, and T21 are done, implement `calc/infer_stage3_chat` as `ECLCHAT`. Use integer-only kernels/runtime and load AppVars in place where supported. Implement the selected architecture, top-32 tie rules, tokenizer/runtime calc result injection, and deterministic sampling. Add/build the smallest fixed-prompt harness, then verify in `[CEmu-standin-rom]`. Do not describe CEmu as a physical calculator.

## S3-T23 — E036 Gate G6

After T22, run exactly three 32-token fixed-seed generations and compare every output byte-for-byte with the integer reference. Measure per-token time in CEmu and report the one-second gate honestly. If parity fails, bisect and fix; if speed fails, follow the runbook's kernel/fallback/MLT sequence and record each attempt. No device claims.

## S3-T24 — End-to-end chatbot in CEmu

After T22, integrate the chat UI, autocomplete, and model runtime. Run one scripted transcript that includes a calc question, a remembered name, and a style switch. Compare transcript bytes to the host integer reference and record per-token times, labelled `[CEmu-standin-rom]`. Keep a screenshot only if the existing harness supports it.

## S3-T25 — Device bundle

After T23, assemble `build/stage3_device_bundle/` with the program, all AppVars, LibLoad list, and README containing exact send/run instructions. Record file list and total bytes. Build `bin_device` as prior device items did. These ignored binary outputs must not be committed.

## S3-T26 — Stage 3 write-up

After T14 and T24, draft `docs/STAGE3_RESULTS.md`: architecture and artifacts, every result with `[host]`, `[host-int]`, `[CEmu-standin-rom]`, or `[device]`, comparisons with E037 and prior art, and explicit device verification status. Use only measured numbers or label estimates. Do not imply a physical-device run.

## S3-T27 — Physical-device handoff

After T25, update H014 with exact bundle paths and steps: jailbreak if still required, send bundle, run ECLCHAT, film it, export result variable into `~/TIG1/inbox/`; retain H002/H007/H008/H010 prerequisites. Since this requires a human and physical calculator, mark `blocked_on_human` and do not claim completion until human evidence is returned.
