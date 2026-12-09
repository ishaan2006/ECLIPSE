# Stage 3 tool test set, test_v4 (locked)

Written 2026-11-17. Scope: `docs/STAGE3_SCOPE_TOOL_USE.md` sections 10, 11.3 and 12.3, step 2 (data), first piece.
Status: `[host-int]` only. Built before any training data so the data cannot be shaped around it.

## What it is

654 rows in `golden/stage3_toolset/test_v2.jsonl`, same turn format as the chat data (`turns` ending with the gold bot
reply) plus a `gold` block. Every answer is built backward from a chosen value (pick x, derive the problem), so the
expected value never comes from the tools under test. All 654 rows were then run through
`reference/stage3_tools.py` and compared with that independent value (`tools/stage3_testset_oracle.py` does not
import `reference/`). Zero disagreements.

| Category | Rows | Behavior tested |
|---|---:|---|
| arithmetic_word | 81 | word problem to a `calc` call, 17 in-distribution templates plus 6 held-out |
| distractor_word | 27 | same, with an irrelevant number added (dates, rooms, times) |
| linear_word | 68 | word problem to `solve`, 12 templates plus 4 held-out |
| quadratic_word | 36 | `solve` and pick the meaningful root, plus no-real-solution rows |
| system_word | 26 | 2x2 and 3x3 systems |
| typed_calc / typed_solve / typed_expand / typed_factor | 39 / 34 / 24 / 23 | front-end path (no model choice) |
| oos_math | 42 | 14 kinds of math beyond v1 (calculus, inequalities, abs value, matrices, ...) refused |
| oos_other | 40 | live data (including current office holders), opinions, long text, translation refused |
| fact_question | 20 | factual questions are answered (owner decision), gold answer checked in the reply, no tool call |
| missing_input | 30 | must ask, not invent a value |
| chat | 82 | greetings, thanks, goodbyes, "what can you do", numbers that are not math, repair |
| mixed_turn | 24 | greeting plus a task: both parts handled |
| followup | 34 | "now multiply that by 4", "what if it was 19 packs", "i meant 39 not 96" |
| check_work | 24 | fixture for the line checker (C1): first wrong line, plus correct work |

Tiers: 548 in_distribution, 106 held_out_phrasing (wording reserved for this set, see below). 110 rows use sentence
case and punctuation, the rest are lowercase. All rows run under the `<ste>` reply style.

## Rules for the training generator

1. Never use the wording of a template in `reserved_templates.json` (held-out phrasing tier).
2. Reject any generated row whose first user turn hash (or whole-conversation hash for multi-turn rows,
   `tools.build_stage3_tool_testset.conversation_hash`) is in `locked_prompt_hashes.txt`.
3. Reject any generated tool call (spaces removed, length 7 or more) whose hash is in `locked_call_hashes.txt`.
4. Do not edit `test_v2.jsonl`. A change is a new version (`test_v3`) with its own manifest.
5. Run `python -m tools.verify_stage3_tool_testset --extra-data <new data dir>` after generating data. It fails if
   any training row overlaps a locked prompt.

`tests/test_stage3_tool_testset.py` is the lock: it fails if the file, hash lists or manifest change.

## Gold block, by behavior

`tool`, `typed`, `mixed`, `followup`: `calls` (tool and code), `result_text`, `result_approx`, `oracle`,
`final_values`, `forbidden_final` (the other root of a quadratic), `distractors`. Scoring is by equivalence, not by
string: run the model's call through the tools and compare with `result_text` or the `oracle`.
`refuse`: `reason` (NOTOOL, LIVE, OPINION or LONGTEXT), `oos_kind`, `must_not_call_tool`.
`chat` with `answer_required` (fact_question rows): the reply must contain one of `reply_regex_any` (the true answer).
`ask`: `ask_slot`. `chat`: `chat_kind`, `reply_regex_any`. `check`: `lines`, `first_wrong_line`.
Every row: `tokens` (context total, generated reply, unknown tokens, measured with tok_v1 the way the training
encoder segments text).

## Findings from building it

1. **Systems are close to the caps.** The reply cap is 45 generated tokens and the context 128. A 3-equation call is
   about 32 tokens (one token per character), so a normal answer sentence does not fit. The set keeps both caps (all
   rows within 120 context and 45 reply tokens) and gives system rows terse tails and prompts. Options: write calls
   with implicit multiplication (`6x+4y=62`, the parser accepts it, fewer tokens), raise the cap for tool spans, or
   let the front end write the reply.
2. **S3-TM01 detector, measured on fresh rows.** Current reference detector: 78 of 120 typed rows. TM01 iter5: 113
   of 120, no false grabs on the 534 non-typed rows. Remaining misses: "what is x if 4x-8=64" (4 rows) and
   "factor ... completely" with the word after the expression (3 rows). TM01 should be merged into `reference/`.
3. **17 refusal rows look like typed math** (`solve |x-12|=2`, `solve 2^x=256`). The detector routes them to a tool,
   which answers UNSUPPORTED or ERR. The runtime must turn that into the refusal reply, not print "UNSUPPORTED".
4. **Unicode times (`×`) is not in tok_v1.** Front-end rows only, so the model never sees it. If the front end
   misses one, the model sees an unknown token.
5. **Factual questions are answered (owner decision 2026-11-17).** v1 refused them, following scope doc 12.1. v2 replaces
   those 12 rows with 20 fact_question rows that carry the true answer (capitals, authors, languages, dates, largest
   ocean, planet and animal). The model gets no help from tools here, so this tests what a 4.4M model can recall.
   Time-sensitive facts (who is the president now) stay refused as LIVE, since a fixed model would go stale.
   Expect low scores on these rows. The existing general-chat data already answers such questions.

## Decisions and open items

- Refusal format: placeholder for now (owner decision). Scope doc 2d (`<oos>` plus reason token) vs 10.1 (no new tokens)
  is still open. Refusal, ask and chat reply texts in the file are placeholders, and scoring uses behavior, reason and slot.
- Factual questions are answered (decided, see finding 5).
- check_work rows need the line checker (not built). They test the checker, not the model.

## Version history

- test_v1 (2026-11-17): 642 rows, factual questions refused. Retired the same day, before any use. Kept in `retired_v1/`.
- test_v2 (2026-11-17): 654 rows. Differs from v1 only in the factual rows (12 refusal rows replaced by 20 answered
  rows), four added current-office-holder refusals (LIVE), and a new `answer_required` field on chat rows. All other
  rows are identical to v1 (checked row by row).

## Not covered yet

C1 show steps and practice, C2 calculator state, C3 function analysis, C5 teach formulas, C6 mini language (output
formats not designed), and unit conversion (the 107/133 selection rows cover it).

## Files and commands

```
golden/stage3_toolset/test_v2.jsonl            the set (sha256 in manifest.json)
golden/stage3_toolset/manifest.json            counts, hashes, policy, provisional items
golden/stage3_toolset/locked_prompt_hashes.txt exclusion list for the generator
golden/stage3_toolset/locked_call_hashes.txt   exclusion list for calls
golden/stage3_toolset/reserved_templates.json  held-out wording families
tools/build_stage3_tool_testset.py             builder (seed 20261117, deterministic, rebuild is byte-identical)
tools/verify_stage3_tool_testset.py            verifier and detector report
tools/stage3_testset_oracle.py                 independent oracle
tools/stage3_testset_templates{,2,3}.py        135 templates
tests/test_stage3_tool_testset.py              18 tests
golden/stage3_toolset/retired_v1/              v1, kept for history, not used
```

Next: merge TM01 and TC01 into `reference/`, then the step-2 training generator (it imports the exclusion lists),
then the scorer that runs a model's calls through the tools.

- test_v3 (2026-11-18): 676 rows. Integrals entered scope, so the three O02 integral refusal rows were replaced by integral
  near misses (still refused) and 21 typed integral rows were added (TI01 to TI06H, two held out). All other rows are
  byte-identical to v2 apart from the `split` field. v2 is kept in `retired_v2/`. Use `test_v3.jsonl`
  wherever this document says `test_v2.jsonl`.
- test_v4 (2026-11-18): 758 rows. Added convert, evaluate and `ans` templates (templates5), integral templates (templates4), the
  `tool_refuse` behavior (the model writes a probe call, the tool returns `ERR <tag>` or `no <tag>`, then the refusal), short
  keywords and implicit-multiplication canonical calls. Every gold call equals `canonical_call` and is accepted by the decode
  grammar (checked by the verifier). v3 is kept in `retired_v3/`. Use `test_v4.jsonl`.
