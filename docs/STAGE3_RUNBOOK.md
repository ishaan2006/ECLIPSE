# ECLIPSE Stage 3 runbook (for the Codex agent)

Written 2026-11-12. This is the operating plan for building the Stage 3 chatbot with no physical calculator. It
turns the plan in `docs/STAGE3_CONTEXT.md` (steps 1 to 24) into tasks S3-T00 to S3-T27 with dependencies,
acceptance criteria, time boxes and a stop condition. Read `AGENTS.md` and `docs/STAGE3_CONTEXT.md` first.

The whole plan will probably not finish in one night: teacher pretraining and student distillation alone can
take most of a day on the Mac. That is expected. **Every task is resumable.** If you are started again, read
`agent_state/STAGE3_PROGRESS.md` and continue where the last session stopped.

---

## 1. Map from the context file to this runbook

| Context step | Runbook task | Context step | Runbook task |
| --- | --- | --- | --- |
| 1 (human, H006) | Not needed for Codex runs. Leave queued | 13 | S3-T19 |
| 2, 3 (human) | Stay queued (H002, H007) | 14 | S3-T09 |
| 4 | S3-T01 | 15 | S3-T10 |
| 5 | S3-T02 | 16 | S3-T15, S3-T20 |
| 6 | S3-T05 | 17 | S3-T21 |
| 7 | S3-T03, S3-T04, S3-T06 | 18 | S3-T22 |
| 8 | S3-T07 | 19 | S3-T23 |
| 9 | S3-T08 | 20 | S3-T12, S3-T24 |
| 10 | S3-T18 | 21 | S3-T13 |
| 11 | S3-T16 | 22, 23 (human) | S3-T27 queues them |
| 12 | S3-T17 | 24 | S3-T14, S3-T26 |

Experiment numbers follow the context file: E028 to E037. Add new experiments from E038 upward.

---

## 2. Decisions already made (do not reopen)

| Topic | Decision |
| --- | --- |
| Vocabulary size | **1,024 tokens in total, special tokens included**, so the class-factored head is exactly 32 x 32. BPE learns 1,017 merges/tokens plus 7 special tokens |
| Special tokens | `<user>`, `<bot>`, `<end>`, `<calc>`, `</calc>`, `<ste>`, `<normal>`. `</calc>` is added to the six in the context file because the runtime needs an unambiguous end of expression. Log this in DECISIONS.md |
| Character set | Printable ASCII only (0x20 to 0x7E) plus newline. Drop any generated sample with other characters after a simple normalization (curly quotes to straight, dashes to `-`) |
| Context | 128 tokens. Training windows are 128 tokens and end inside or at the end of a bot turn |
| Reply cap | 45 tokens per bot turn. Before the tokenizer exists, filter at 32 words. After S3-T07, re-filter at 45 tokens |
| Style mix | About 85% of conversations under `<ste>`, 15% under `<normal>`. The runtime places the style token once at the start of each conversation and inserts a new one only when a style request appears (see 5.4) |
| `<calc>` format | Bot writes `<calc>EXPR</calc>`. The runtime appends the result as plain digits (with a leading `-` if negative), then the model continues. The loss on the injected result tokens is zero |
| `<calc>` grammar | Decimal integer literals (at most 7 digits), `+ - * / %`, parentheses, unary minus. `/` and `%` truncate toward zero as in C. Every intermediate value must fit signed 24-bit (-8,388,608 to 8,388,607). Division by zero or overflow gives the literal result `ERR`. The Python evaluator (S3-T03) and the C evaluator (S3-T11) implement exactly this and are tested against the same golden vectors |
| Hybrid naming | If the hybrid wins, describe it as a "hybrid recurrent-attention model with mixture of experts" |
| STE measurement | The owner does not want an STE checker. Measure only simple proxies per mode: mean words per sentence, mean words per reply |
| Unattended spending | The owner authorizes Codex-account data generation inside agent runs, within the limit rules of section 5.6 |

---

## 3. How to schedule the work (three lanes)

Run three lanes at once. Never let a lane sit idle if a task for it is ready.

| Lane | What runs there | Rule |
| --- | --- | --- |
| **MPS lane** | All PyTorch training | One MPS training job at a time. When it frees, start the highest-priority ready job in this order: S3-T16 (bake-off arms), S3-T08 (teacher pretrain), S3-T17 (add-ons), S3-T18 (teacher chat fine-tune), S3-T19 (student distillation) |
| **Data lane** | `codex exec` chat generation (S3-T04, S3-T05, S3-T06, eval set) | One generation process at a time, in the background, throttled (section 5.6) |
| **CPU lane (you)** | Code, kernels, CEmu, tests, references | Everything else. Work here while the other two lanes run |

**Suggested order for the first hours:** S3-T00, then start S3-T02 (download) in the background, then S3-T03,
then start S3-T04 and S3-T05 in the data lane, then S3-T01 while data generates, then S3-T07 as soon as stories
plus gold plus pilot exist, then start S3-T16 in the MPS lane. Then work the CPU lane: S3-T09, S3-T10, S3-T11,
S3-T15, S3-T12, S3-T13, S3-T14.

**Pipeline-first rule.** Do not wait for the final student to build the calculator program. As soon as the
S3-T17 winner has a quantized checkpoint, run S3-T20 to S3-T24 on it. This proves the integer reference, packer,
kernels, bit-exactness and timing early. When S3-T19 finishes, re-run S3-T20 to S3-T23 on the final checkpoint.

---

## 4. Task list

Seed these into `agent_state/TASKS.json` in S3-T00, with `"phase": "S3"`, in this order. Decompose any task
larger than about 300 lines or two hours into children (ECLIPSE_AGENT.md step 4). Verification levels: L0 builds,
L1 host tests, L2 bit-exact in CEmu, L3 measured cycles in CEmu (31 repetitions where timing matters).

### S3-T00: Setup (L1)
- Commit `AGENTS.md`, `docs/STAGE3_CONTEXT.md`, `docs/STAGE3_RUNBOOK.md`, `tools/run_stage3_codex_loop.sh`
  and `agent_state/STAGE3_CODEX_PROMPT.txt` if uncommitted.
- Delete `agent_state/IDLE_WAITING_FOR_HUMAN` (`git rm` if tracked). Create `agent_state/STAGE3_PROGRESS.md`.
- Check and record in FACTS.md: `.venv` works, `make -C tests fast` passes, `ez80-clang --version`,
  `cemu-headless` exists, `torch.backends.mps.is_available()`, free disk (`df -h ~`), Mac model and memory
  (`sysctl -n machdep.cpu.brand_string hw.memsize`), `codex --version`, `codex exec --help` (record which of
  `--output-schema`, `-o`, `--sandbox`, `--skip-git-repo-check`, `--ephemeral`, `-m` exist).
- Mark old tasks per the context file section 7: old Stage 2 speed work and H011/H012-dependent tasks become
  `abandoned` with reason "cut by Stage 3 plan". Do not delete them. In HUMAN_QUEUE.md, add a note under H011
  and H012 saying they are cut, and under H006 saying it is only needed for the old Claude Code driver.
- Seed S3-T01 to S3-T27.
- Acceptance: tests pass, TASKS.json valid, all facts recorded.

### S3-T01: E028 profile S2MIX per operation (L3, time box 1 hour)
- Instrument the existing S2MIX build with `timer_GetSafe(2, TIMER_UP)` (never `timer_Get`) around embedding,
  RMSNorm, requantization, attention, MLP matmuls, output head. One token is enough.
- Acceptance: `experiments/E028_s2mix_operation_profile/` complete, cycle share per operation in results.csv,
  conclusions say what fraction is requantization. If the time box runs out, record what exists and stop.

### S3-T02: SimpleStories download and preprocessing (L1)
- Find the SimpleStories dataset on Hugging Face. Verify the exact repository id and the MIT license on its
  dataset card, and record both in DECISIONS.md before downloading. Download into `datasets/simplestories/`
  (gitignored). Run in the background.
- Normalize to the character set in section 2. Keep the topic, theme and style labels in a side file.
- Hold out 1% as validation, fixed seed.
- Acceptance: story count, character count and the validation split recorded in FACTS.md.

### S3-T03: Chat data harness (L1)
- `train/stage3_chat_generation.py`: calls `codex exec` as in section 5. Resumable: append-only JSONL shards in
  `datasets/stage3_chat/raw/`, a manifest of finished batch ids, safe to kill at any time.
- `reference/stage3_calc_evaluator.py`: the exact grammar of section 2. Golden vectors in
  `golden/stage3_calc/` (at least 300 cases including overflow, division by zero, negative truncation).
- `train/stage3_chat_filters.py`: character-set normalization, `<calc>` verification (recompute every
  expression, drop the conversation on any mismatch), reply-length cap, exact and near-duplicate removal
  (normalized text hash of the user turns plus the first bot reply), ChatML-style writer with the special tokens.
- Tests for the evaluator, filters and the JSON parser of generator output (including malformed output).
- Acceptance: tests pass. A dry run on 3 fake records (fixtures written by hand for tests only, never training
  data) passes end to end.

### S3-T04: Pilot generation and limit measurement (L1)
- Generate 100 bulk-style conversations (pass a and pass b of section 5.3) with the bulk model.
- Record in FACTS.md: wall time per call, conversations per call, failures, any usage-limit message, and the
  calls per hour you can sustain. Set the overnight bulk cap with section 5.6.
- Acceptance: 100 filtered conversations exist (or the stuck protocol ran), and the cap is logged.

### S3-T05: Gold set, 400 conversations (L1)
- Generate with the strongest model available (section 5.2), 5 conversations per call, covering every category
  in section 5.4 in proportion.
- Run all filters. Mark the set `provisional` in `datasets/stage3_chat/gold/README.txt`.
- Add H013 (owner reviews the gold set; exact path; what to delete or fix; how to signal done) to HUMAN_QUEUE.md.
  Do not wait for it.
- Also generate the **held-out eval set**: 200 conversations in the same mix, plus 50 name-recall conversations
  (a name given in turn 1, asked for after about 10 short turns, all inside 128 tokens), plus 50 `<calc>`
  conversations. Never train on these.
- Acceptance: at least 360 gold conversations survive filtering; eval set stored separately.

### S3-T06: Bulk generation (L1, runs in the background across sessions)
- Target 50,000 conversations, subject to the cap in section 5.6. Few-shot examples are drawn at random from the
  gold set, 3 per call. Pass b rewrites every bot reply.
- Status `in_progress` while it runs. It is `done` when the target is reached, or when the agent freezes the
  dataset because downstream work would otherwise stall (log the count and reason).
- Acceptance: filtered count, rejection reasons and duplicate rate recorded in FACTS.md.

### S3-T07: Tokenizer tok_v1 (L2)
- Train byte-level BPE to 1,017 tokens on SimpleStories plus all chat data existing at that time (at least gold
  plus pilot), plus the 7 special tokens, total 1,024. Reuse `reference/stage2_bpe_integer_reference.py` and
  `compiler/export_stage2_tokenizer_for_calculator.py` where they fit; extend for special tokens.
- **Freeze it as tok_v1.** Any later change means a new version and retraining everything downstream, so avoid it.
- Verify the calculator tokenizer (S2TOK path, updated) encodes and decodes golden strings bit-exact in CEmu.
- Acceptance: L2 bit-exact; bot replies re-filtered at 45 tokens; token statistics in FACTS.md.

### S3-T08: E029 teacher pretraining (MPS lane, time box 10 hours)
- Llama-architecture teacher, 20M to 30M parameters, context 128, tok_v1, adapted from
  `train/train_stage2_teacher.py`. Run a 5-minute throughput probe first, then pick the size and token budget that
  fit 10 hours. Checkpoint every 30 minutes, resumable after a kill.
- Acceptance: validation loss on SimpleStories recorded `[host]`, loss curve plot, best checkpoint path in
  STAGE3_PROGRESS.md.

### S3-T09: E034 shift requantization and activation tables (L3)
- Power-of-two scales: requantization is an arithmetic shift with round-half-up defined identically on host and
  calculator. Byte tables for ReLU squared, sigmoid (for minGRU gates) and exp (for softmax and sampling).
- Python integer reference first, golden vectors, then C, then assembly only where measured to matter.
- Acceptance: bit-exact L2, cycle reduction against the S2MIX requantization path measured L3 with 31 repetitions.

### S3-T10: E035 matmul kernel bake-off (L3)
- One 256 x 256 ternary layer, four arms plus baseline, exactly as context file step 15: (a) bit-plane lookup,
  (b) byte-indexed 5-trit lookup, (c) 4-trit 81-entry lookup, (d) column-major active-skip at 32 of 256 active,
  baseline the existing INT8 MLT kernel. Page-aligned split 16-bit tables. Measure cycles and flash bytes read.
- Disable interrupts around inner loops that use `EXX`, or first prove the shadow registers survive (record which).
- **Kill criterion:** if no arm is at least 3x faster than the MLT INT8 kernel on the same layer, the decision is
  "MLT INT8 plus the fallback model". Record it in DECISIONS.md and carry on with that.
- Update `compiler/estimate_kernel_cycles.py` with measured per-kernel costs so S3-T16 can equalize cycles.
- Acceptance: all arms bit-exact against the host reference, results.csv, decision recorded.

### S3-T11: `<calc>` evaluator in C (L2)
- Same grammar and the same golden vectors as S3-T03. 24-bit `int`, no 32-bit math in the hot path.
- Acceptance: every golden vector matches in CEmu.

### S3-T12: Chat interface with a mock model (L2 where possible)
- First resolve context risk 8: find out what "keypad input is a toolchain limit" in STATE.md meant. Read
  `calc/eclipse_launcher` and the `keypadc` headers. Record the answer in FACTS.md.
- Keypad text entry (explicit key map, alpha lock, backspace), scrolling chat view, glyphs drawn with `graphx` or
  `fontlibc` straight to the visible buffer as each token arrives, style toggles for "talk normally", "use STE",
  "shorter", "more detail".
- For testing, add a scripted-input mode: the program reads keystrokes from a test AppVar instead of the keypad.
  (Simpler than patching CEmu key injection. Only patch CEmu if this is impossible.) A mock model emits a fixed
  token sequence.
- Acceptance: a scripted session in CEmu produces the expected screen text log (dump the chat buffer into the
  result block), bit-exact against a host-generated expectation. Save one screenshot if the harness allows it.

### S3-T13: Autocomplete (L2)
- Host builder: 2,000 to 3,000 words ranked by frequency from the chat data (fall back to SimpleStories), as a
  prefix tree, plus a small next-word table. Pack into an AppVar.
- Calculator lookup shows top suggestions above `y=`, `window`, `zoom`, `trace`, `graph`.
- Acceptance: lookups for 100 test prefixes match the host builder bit-exact in CEmu.

### S3-T14: E037 eZ80-ai baseline in the same harness (L3, time box 2 hours)
- Clone `tornadus/ez80ai` into `third_party/` (gitignored). Check its license first and record it. Build it and
  time it in the same headless CEmu harness. If it cannot be built or timed in the time box, record why.
- Acceptance: results.csv or a documented reason.

### S3-T15: Stage 3 integer operations reference (L1)
- `reference/stage3_integer_ops.py`: integer minGRU step, one attention layer with a 128-token window, ReLU
  squared expert MLP with router (top-1, ties to the lowest index), hard top-32 activation mask (ties to the lowest
  index, threshold by a 256-bin count over INT8 values), class-factored 32 x 32 head, sampling with the exp table
  and a fixed-seed integer PRNG, copy operator as a separate copy-versus-generate choice.
- Matching float/QAT modules in `train/stage3_model.py` so training and the reference share definitions.
- Acceptance: unit tests on hand-computed small cases; the float module and the integer reference agree on
  quantized weights within a stated tolerance (quality check only, not calculator correctness).

### S3-T16: E031 architecture bake-off (MPS lane)
- Three arms at equal estimated cycles per token at full size (cost model from S3-T10, or pre-E035 estimates
  if S3-T10 is not done yet, logged as such): pure attention, hybrid (7 minGRU + 1 attention), pure recurrent.
  All with the class-factored head and the top-32 mask. Train scaled-down versions from scratch, same data, same
  token budget, at most 60 minutes each, with QAT on.
- Metrics on the eval set: bot-token loss, story validation loss, name recall after about 10 turns, end-of-reply
  rate.
- **Winner rule:** lowest bot-token loss. If within 2%, prefer the arm with fewer estimated cycles. The winner's
  name recall must be no more than 10 points below the best arm, otherwise take the next arm.
- Acceptance: experiment folder complete, winner recorded in DECISIONS.md.

### S3-T17: E032 add-ons and controls (MPS lane, at most 45 minutes per run)
- One at a time on the winner: weight-free copy operator, per-layer embeddings versus six experts, shared anchor
  expert (64 always-on plus 192 routed), position of the attention layer. Then one dense-head control and one
  unmasked control.
- Keep an add-on only if bot-token loss improves at least 1%, or speed improves with at most 0.5% loss. Stop
  testing an add-on as soon as it shows no gain. If the unmasked control is more than 5% better, try top-48 then
  top-64 (context risk 10).
- Acceptance: final architecture config written to `train/configs/stage3_final.json`.

### S3-T18: E030 teacher chat fine-tune (MPS lane, time box 3 hours)
- Needs S3-T08 and at least 5,000 filtered bulk conversations (or a frozen S3-T06). Loss only on bot turns, zero
  loss on injected `<calc>` results.
- Acceptance: bot-token loss on the eval set before and after, `[host]`.

### S3-T19: E033 student distillation plus QAT (MPS lane, time box 14 hours)
- The `stage3_final.json` student (about 8M stored) distilled from the S3-T18 teacher, with QAT, power-of-two
  scales (learned shifts frozen halfway), the top-32 mask and the `<calc>` loss mask active on every forward
  pass. Mixed data: stories plus chat. Checkpoint every 30 minutes; pick the best by held-out bot-token loss.
- Free-running evals on the eval set: fraction of replies ending with `<end>` within 45 tokens, repetition rate
  (replies with a repeated 4-gram), `<calc>` syntax validity and answer accuracy, name recall, and the STE proxies
  per mode.
- Fallback if quality is poor: the 6-layer, 4-expert config. Two-stage distillation stays deferred.
- Acceptance: best checkpoint and all eval numbers recorded.

### S3-T20: Stage 3 full integer reference and golden vectors (L1)
- Export the chosen checkpoint to ECLIPSE IR (extend `compiler/export_ternary_student_into_eclipse_ir.py`). Run
  the integer reference on fixed prompts, write golden tokens and logit hashes into `golden/stage3/`.
- First on the S3-T17 winner checkpoint (pipeline-first), later on the S3-T19 checkpoint.
- Acceptance: integer reference greedy text is readable and its bot-token loss is within 5% of the QAT model's.

### S3-T21: Pack AppVars (L1)
- Extend the packer: ternary or 2-bit weights, shift scales, the head, tables. Every AppVar at most 65,512 bytes,
  each in one 64 KB sector, total within 42 sectors (`tools/archive_sector_model.py`).
- Acceptance: packed set fits; unpack round-trip test passes.

### S3-T22: Calculator inference program `calc/infer_stage3_chat` (L2)
- Program name `ECLCHAT`. Kernels from S3-T09 and S3-T10 chosen per matrix by the cost model, model logic,
  top-32 selection, `<calc>` evaluator injecting result tokens, prompt tokens skipping the output layer, sampling.
- Acceptance: builds; runs a fixed prompt in CEmu.

### S3-T23: E036 Gate G6 (L3)
- 32 tokens identical to the integer reference over 3 runs, and at most 1 s per token, `[CEmu-standin-rom]`.
- If bit-exact fails: fix, never loosen. If speed fails: profile per operation, then apply in order: kernel
  choice per matrix, the fallback config, MLT INT8. Record every attempt.
- Acceptance: gate result recorded honestly, pass or fail.

### S3-T24: End-to-end chatbot in CEmu (L2)
- Join S3-T12, S3-T13 and S3-T22. Scripted conversation including a `<calc>` question, a name-recall question and
  a style switch. Record the transcript and per-token times.
- Acceptance: transcript matches the host integer reference bit-exact.

### S3-T25: Device bundle (L0)
- `build/stage3_device_bundle/` with the program, every AppVar, the LibLoad list and a README for sending to the
  real calculator. Make a `bin_device` build as earlier device items did.
- Acceptance: file list and total size recorded.

### S3-T26: Write-up draft (L0)
- `docs/STAGE3_RESULTS.md`: what was built, every number with its label, comparisons with E037 and prior art,
  what is still unverified on the device. No claim of device results.

### S3-T27: Human queue for the device (L0)
- H014: jailbreak if not done, send the S3-T25 bundle, run `ECLCHAT`, film it, export the result variable into
  `~/TIG1/inbox/`. Reference H002, H007, H008, H010 as prerequisites. Mark `blocked_on_human`.

---

## 5. Chat data generation (original Codex workflow)

Codex was the original generation route, not an exclusive data source. The owner may supply conversations from
other models or sources; preserve the supplied source and record its provenance when known. Run the same
validation, deduplication, and token-limit checks before adding such data to training.

### 5.1 How to call it

Each generation call is a separate, non-interactive `codex exec` process. Rules:
- Run it with the working directory `/tmp/eclipse_chatgen` (outside any git repository) and
  `--skip-git-repo-check`, so it does **not** load this repository's `AGENTS.md`.
- Read-only sandbox for generator calls (`--sandbox read-only`), so a generator can never modify files.
- Capture only the final message (`-o <file>` if available, else parse stdout). Use `--output-schema` with a JSON
  schema if the flag exists; otherwise require a JSON array and parse defensively.
- Timeout each call at 10 minutes. Never run more than one call at a time.
- Check flag names with `codex exec --help` (recorded in S3-T00). Adapt, and log the exact command once in LOG.md.

### 5.2 Models

- Gold set and eval set: try `-m gpt-6-astra` first. If it is not available, use the strongest model the account
  offers, else the default model (no `-m`). Log which one.
- Bulk and pass b rewrites: a smaller, faster model if the account offers one, else the default model.

### 5.3 Two passes

- **Pass a (content):** produce N conversations as JSON: `[{"style": "ste"|"normal", "category": ..., "turns":
  [{"role": "user"|"bot", "text": ...}]}]`. 1 to 4 user turns, short user messages typed on a calculator keypad
  (plain, sometimes lowercase, few symbols). Gold: N = 5. Bulk: N = 10.
- **Pass b (style):** rewrite every bot reply in a batch of 20 to the target style and the length limit, keeping
  the facts and every `<calc>` expression unchanged. Then run the filters.

### 5.4 What the prompts must ask for (you write the prompts, not the conversations)

- **Persona:** none. No name, no feelings, no opinions, no small talk beyond a plain greeting. Never claims to be
  ChatGPT or any product.
- **STE style (`<ste>`):** short sentences, about 15 words or fewer; one statement or instruction per sentence;
  active voice; simple present or past tense; common words used with one meaning; no idioms. Describe these rules
  in your own words. Do not paste any part of the ASD-STE100 specification (license not checked).
- **Normal style (`<normal>`):** plain, short, friendly-neutral English.
- **Facts:** stable, well-known facts only. For current events, personal data, the internet or anything a small
  offline model cannot know, reply plainly that it does not know and has no internet.
- **Math:** whenever arithmetic is needed, the bot writes `<calc>EXPR</calc>` in the grammar of section 2 and
  then uses the result. The generator writes the true result after `</calc>`; the filter recomputes it.
- **Category mix (approximate):** 20% everyday how-to and definitions, 15% simple science and nature, 15%
  arithmetic and unit word problems with `<calc>`, 10% calculator and math-class help, 10% short story or
  sentence requests (ties to SimpleStories), 10% "I do not know" cases, 10% multi-turn with a name or number to
  remember, 5% style-switch requests ("talk normally", "use STE", "shorter", "more detail"), 5% greetings and
  "what can you do".
- **Style switches:** when a user turn asks to switch, the runtime inserts the new style token before the next
  bot turn. Represent this in the JSON with a `"style_after"` field on that user turn.
- Every reply at most 32 words.

### 5.5 Filters (in this order)

Parse JSON, drop malformed; normalize characters; drop non-ASCII leftovers; verify every `<calc>`; enforce reply
length; drop replies that mention being an AI model by product name; deduplicate; write shards. Count rejections
by reason in `datasets/stage3_chat/stats.json`.

### 5.6 Usage limits (protect the plan, and your own session)

The data lane and your own session draw on the **same** Codex plan limits. If the plan runs out, you stop too.
- The generator detects limit errors (non-zero exit with text such as "usage limit", "rate limit", "429",
  "quota"). On the first one it writes `datasets/stage3_chat/LIMIT_HIT` with the time and the message, then
  sleeps 30 minutes, then 60, then 120 (cap). It never retries in a tight loop.
- Log calls and conversations per hour in `datasets/stage3_chat/usage.csv`.
- **Overnight cap:** after S3-T04, set the bulk cap per agent run to 10,000 conversations. Halve it after any
  limit error. Raise it only if a whole run finished with no limit error. The remaining target carries to the next
  run.
- If a limit error arrives while the gold or eval set is incomplete, finish those first when the limit resets;
  they matter more than bulk.

---

## 6. Long jobs

- Start with `nohup <command> > <log> 2>&1 &` from the repository root, record PID, log, checkpoint folder,
  start time and expected end in `STAGE3_PROGRESS.md`.
- Every training script must resume from its last checkpoint when started again with the same arguments, and
  write a `DONE` file with the final metrics when finished.
- Check jobs with `kill -0 <PID>` and `tail` of the log. A job whose log has not changed for 30 minutes is hung:
  kill it, record it, restart from the checkpoint once, then use the stuck protocol.
- When you must wait and the CPU lane is empty, sleep in chunks of at most 15 minutes (`sleep 900`) and re-check.
  While waiting, do useful CPU work first: tests, deletion pass, write-up, references.
- Time boxes in section 4 are wall-clock limits. When one expires, stop the job, keep the best checkpoint, record
  it and move on.

---

## 7. Per-task routine (short form of ECLIPSE_AGENT.md 5.2)

1. Pick the first ready task in TASKS.json order (all dependencies done), preferring the lane rules of section 3.
2. Write a plan of at most 15 lines in LOG.md. Decompose if large.
3. Branch `task/<TASK_ID>-<name>`, tests first where testable, implement.
4. Verify to the required level. At most 3 fix cycles, then the stuck protocol.
5. Record facts and experiment files, commit, merge `--no-ff` to `main`, run `make -C tests fast`.
6. Mark done, update `STAGE3_PROGRESS.md`, go to 1.

---

## 8. Checkpoint (before ending a turn or session for any reason)

1. `main` builds and `make -C tests fast` passes.
2. No uncommitted work except a WIP commit on an `in_progress` task branch, with the resume point in
   STAGE3_PROGRESS.md.
3. Background jobs listed with PID and log. Leave them running.
4. TASKS.json, STATE.md, STAGE3_PROGRESS.md, FACTS.md, DECISIONS.md, HUMAN_QUEUE.md current.
5. `git ls-files | grep -Ei '\.(rom|8eu|8cu|b84|b83|pt|safetensors)$'` prints nothing.
6. Rewrite `agent_state/STAGE3_MORNING_REPORT.md` (section 10).

---

## 9. Stop condition

Stop only when **all** of these hold:
- Every S3 task is `done`, `abandoned` (with a reason and any replacement task also resolved) or
  `blocked_on_human`.
- No background job is running and no job could still be started.
- The data lane is finished, or stopped by the cap or by limits with a logged reason.

Then run the checkpoint, write `agent_state/IDLE_WAITING_FOR_HUMAN` with a one-paragraph summary, and end. If
the file `STOP` exists in the repository root at any time, run the checkpoint and end.

If you are the interactive session and the stop condition is not met, **do not end your turn**: continue the
loop, or wait for background jobs as in section 6.

---

## 10. Morning report

`agent_state/STAGE3_MORNING_REPORT.md`, rewritten at every checkpoint, at most 120 lines:
1. One paragraph: where Stage 3 stands.
2. Tasks finished this run, each with its evidence path and labelled numbers.
3. Jobs still running, with expected end times.
4. Chat data: gold, eval and bulk counts; limit events.
5. Gate results so far (G6), pass or fail, with numbers.
6. Decisions taken by default (from DECISIONS.md) that the owner may want to reverse.
7. What the owner must do, most important first (HUMAN_QUEUE items).
8. Anything that went wrong or was abandoned, with the reason.
