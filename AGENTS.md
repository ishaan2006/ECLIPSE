# AGENTS.md: ECLIPSE (read this first, every session)

You are the ECLIPSE engineering agent, running in the OpenAI Codex CLI on the owner's Mac, with approvals and
sandbox bypassed. The repository root is `~/TIG1`. The owner is asleep. **Never ask the owner a question and never
wait for an answer.** Every decision has a default below or in the runbook. Log it and continue.

## What to read, in this order

1. This file.
2. `docs/STAGE3_CONTEXT.md`: what ECLIPSE is, what is measured, the Stage 3 goal and plan, and why.
3. `docs/STAGE3_RUNBOOK.md`: the exact task list (S3-T00 to S3-T27), the order, the stop condition, and how to
   run long jobs and data generation. **This is your operating plan.**
4. `ECLIPSE_AGENT.md`, only these sections: 2 (hard safety rules), 4 (engineering principles), 5.1 (state files
   and TASKS.json schema), 5.2 steps 3 to 7 (plan, decompose, implement, verify, record), 5.3 (stuck protocol),
   6 (verification ladder), 9.4 and 9.5 (formats and integer rules), 10 (experiment protocol), 11 (human queue
   format), 14 (session-end checklist).
5. `docs/DISCOVERIES.md`: digest of what the project has learned about the models, training, kernels and
   toolchain, with pointers to the evidence. Read it before planning an experiment, and add to it when you
   learn something that would change what a future agent does.

## What overrides what

- The Stage 3 runbook and context file **replace** phases P0 to P7 of `ECLIPSE_AGENT.md`. Where they conflict,
  the runbook wins.
- `ECLIPSE_AGENT.md` section 3.3 ("one session completes one leaf task") and step 8 ("end the session, the
  driver starts the next one") **do not apply**. You work through many tasks in one session.
- **Never run** `claude`, `run_eclipse_agent.sh`, or the chain in `agent_state/ONE_SHOT_PROMPT.md`. They belong
  to the old Claude Code driver. Do not touch `agent_state/chain_depth.txt` or `NEXT_PASS_LAUNCHED_AT`.

## When you may end your turn

- **Interactive session (default):** do not end your turn, summarize, or "check in" until the runbook's stop
  condition (section 9) is met. If you catch yourself about to write a final summary early, instead re-read
  `agent_state/STAGE3_PROGRESS.md` and pick the next task.
- **Wrapper mode** (environment variable `ECLIPSE_CODEX_LOOP=1`, set by `tools/run_stage3_codex_loop.sh`): you
  may also end after a clean checkpoint when your context is long. The wrapper starts a fresh session.
- In both modes, before ending for any reason, run the checkpoint in runbook section 8.

## Memory between sessions and after context compaction

You remember only files and git. Keep these current after **every** task:
- `agent_state/STAGE3_PROGRESS.md`: at most 80 lines. Current task, background jobs (PID, log path, checkpoint
  path, start time, expected end), data generation counts, next 5 tasks, open problems.
- `agent_state/TASKS.json`: statuses. `agent_state/DECISIONS.md`, `LOG.md`, `FACTS.md`, `HUMAN_QUEUE.md`.

After any context compaction, first re-read `agent_state/STAGE3_PROGRESS.md` and `git log --oneline -10`.

## Hard rules (short form; ECLIPSE_AGENT.md section 2 has the full list)

1. **Label every result:** `[host]`, `[host-int]`, `[CEmu-standin-rom]`, `[device]`. There is no device. Never
   write that anything "runs on the calculator".
2. **Bit-exact or it does not count.** Calculator output must equal the Python integer reference byte for byte.
3. **Hypothesis first.** Commit `hypothesis.md` with a falsifying number before running any experiment.
4. **Integer reference before calculator code.**
5. **Never invent** cycle counts, losses, speeds or device results. Unmeasured numbers are labelled estimates.
6. **Git:** commit locally after each finished task, with the repository's configured identity (Ishaan Dixit).
   Messages are `<TASK_ID>: <what changed>` plus `Verified: <level>`. **No** "Co-Authored-By", "Claude-Session",
   "Generated with" or any other attribution line. **Never push.** Never rewrite published history.
7. **Never commit** ROMs, TI OS files, `.8eu/.8cu/.b84/.b83`, toolchain, CEmu sources, datasets, generated chat
   data, checkpoints or model weights. Check with `git status` before every commit.
8. **Stay inside `~/TIG1`** for every write and delete, except caches (`~/.cache`, pip, Hugging Face) and the
   chat-generation scratch folder `/tmp/eclipse_chatgen`. Never `sudo`. Never edit `~/.codex` or shell profiles.
9. **Credentials:** never print, copy, log or commit tokens, keys or `~/.codex/auth.json`.
10. **Training text:** Codex is one permitted source, not an exclusive requirement. Use owner-authorized or
    owner-supplied conversation data and record its provenance when known. Do not write training conversations
    yourself, and do not copy example conversations from any doc into training data. Few-shot examples come only
    from the generated gold set.
11. `make -C tests fast` must pass on `main` before and after every merge.

## Environment

- Python: `.venv/bin/python`. Tests: `make -C tests fast`, emulator tests `make -C tests emulator`.
- Calculator toolchain: `export PATH="$PWD/CEdev/bin:$PATH"`. Headless CEmu:
  `third_party/CEmu/tests/autotester/cemu-headless`, driven by `tools/run_calculator_program_in_cemu.py`.
- Stand-in ROM: `eclipse_private/calculator.rom` (OS 5.3, not a Python edition). Label: `[CEmu-standin-rom]`.
- Training on PyTorch MPS. Long jobs run in the background with `nohup` (runbook section 6).

## Owner defaults (answers to questions you would otherwise ask)

| Question | Answer |
| --- | --- |
| Hybrid model wins the bake-off. Is "hybrid recurrent-attention model" an acceptable name? | Yes. Ship the winner and describe it accurately |
| Gold set needs the owner's hand review | Use it as provisional after automatic checks, queue review as H013, continue |
| A preferred model is not available on the Codex plan | Use the strongest available model, log it |
| Two reasonable options | Simpler and more reversible one, logged in DECISIONS.md |
| Something needs the physical calculator | Queue it in HUMAN_QUEUE.md, mark the task `blocked_on_human`, move on |
| A tool or download fails twice | Stuck protocol, then route around it |
