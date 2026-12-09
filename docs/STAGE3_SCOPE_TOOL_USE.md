# Stage 3 scope change: a tool-using model

Written 2026-11-17. Owner decision. Status: a plan, except section 10 step 1 (reference tools built, `[host-int]`).
Sections 11 (capabilities beyond tool calls) and 12 (general language skills) added the same day.
This file supersedes the goal in `docs/STAGE3_CONTEXT.md` section 4 ("an interactive chatbot"). Hardware limits,
project rules, labels and the bit-exact requirement in that file still apply.

## 1. The new goal

A small language model on the TI-84 Plus CE that, for each request:

1. **Picks the tool that fits the task** from a library of saved formulas and other tools.
2. **Chains several tools** when the task needs more than one step.
3. **Recognizes requests outside its scope** and tells the user plainly what it cannot do.
4. **Asks for missing information** when a tool fits but an input is missing.

Tools are written by the owner on the Mac and shipped as a library. There is no fixed limit on how many: adding a
tool means writing one tool card (section 4), and data generation and fine-tuning are automated around it.

What stays the same: the 6-layer hybrid student, the integer runtime, the decode constraint, `<calc>` and the C
numeric services already built (T046 to T051: typed conversions, rationals, decimal fixed point, small systems and
roots, approximate functions, intervals and stoichiometry). `<calc>` becomes one tool among many.

## 2. The five behaviors, with worked examples

Notation: `‹GEO›` and `‹07›` are single tokens (section 3). Results are injected by the runtime, as `<calc>`
results are today. Values below are worked by hand, not model output.

**a. One tool.**
```
user: kinetic energy of a 2 kg ball at 3 m/s
bot:  <tool>‹PHY›‹03› 2,3</tool> 9 J. The kinetic energy is 9 J.
                                  └ injected: card PHY.03 = 0.5*m*v^2, m = 2 kg, v = 3 m/s
```

**b. A chain.** The result of one call is a number in the context, so the existing number constraint already lets
the next call copy it. No new mechanism is needed for passing results.
```
user: how many cans of paint for a round table, radius 3 ft, one can covers 50 sq ft
bot:  <tool>‹GEO›‹01› 3</tool> 28.27 sq ft.            GEO.01 circle area: pi*r^2
      <tool>‹HOM›‹04› 28.27,50</tool> 1 can.          HOM.04 cans needed: ceil(area / coverage)
      You need 1 can.
```
Chains are type-checked by the runtime: the output unit of one call must fit the input unit of the next
(sq ft into an area argument). A unit mismatch is caught before evaluation.

**c. Plain arithmetic** stays a tool: `<calc>13+29</calc> 42`.

**d. Out of scope.**
```
user: what is the weather tomorrow
bot:  <oos>‹LIVE› I cannot get live information. I can do math, unit conversions and saved formulas.
```
The `<oos>` token is followed by one reason token (`‹LIVE›` live data, `‹NOTOOL›` no matching formula, `‹OPINION›`,
`‹LONGTEXT›`, ...). The reply text comes from a fixed template per reason, so a refusal is short and always the same.

**e. Missing input.**
```
user: how far does a car go in 3 hours
bot:  <ask>‹KIN›‹01› speed? What is the speed of the car?
```
`<ask>` names the tool and the missing argument from its card, then a template question.

## 3. Representation choices

| Item | Choice | Why |
|---|---|---|
| Tool identity | Two tokens: a category token (up to 32) and a slot token (up to 32), so up to 1,024 tools for 64 new vocabulary entries | Same shape as the class-factored output head. One model step chooses the category, the next the tool inside it. A thousand tools does not mean a thousand tokens |
| Choosing the tool | A keyword index over the cards narrows to a shortlist before the model decides. Decoding is constrained to shortlisted categories and slots | The model chooses among a few, not among all. The shortlist also catches out-of-scope requests (nothing matches) |
| Arguments | Comma-separated, in the order on the card. Each argument must be a prompt number, a unit constant or an earlier result (the existing constraint, extended). The arity is fixed by the card | Copy errors were the main failure before E048. The same constraint fixed most of them |
| Units | The front end tags each prompt number with its unit. The runtime converts a compatible unit to the card's unit (grams to kg) with the T046 conversion service, and rejects an incompatible one | Units tell which number is which argument (2 kg must be the mass), which attacks the binding errors seen in D002 |
| Out of scope | `<oos>` plus a reason token, then a template | Trainable and testable as a classification, and the text cannot drift |
| Missing input | `<ask>` plus tool tokens and an argument name, then a template | Same |
| New special tokens | `<tool>`, `</tool>`, `<oos>`, `<ask>`, reason tokens, 32 category and 32 slot tokens | `tok_v1` has 1,024 pieces. Adding tokens needs a tokenizer revision, new embedding rows, exporter and goldens. Alternative: reassign the rarest existing pieces |

## 4. The tool card

One record per tool, written on the Mac, compiled into an archive AppVar.

| Field | Example (PHY.03) | Bytes (estimate) |
|---|---|---|
| Id | category PHY, slot 03 | 2 |
| Keywords | kinetic, energy, moving, motion, ke | 10 to 30 (hashed) |
| Arguments | m: mass, kg; v: speed, m/s | 2 per argument plus unit ids |
| Body | postfix bytecode `0.5 m v v * * *`, or a call to a C service id, or a table lookup | 8 to 30 |
| Output unit | J | 2 |
| Reply template | "The kinetic energy is {r} {u}." | 0 to 40 (or shared) |
| Phrasings (Mac only) | 3 to 5 example questions with argument ranges | Not shipped. Used to generate training data |

At about 40 to 80 bytes per shipped card, 1,000 tools is about 40 to 80 KB, one or two archive sectors
(arithmetic, not measured). Tool kinds:

1. **Formula**: postfix bytecode run by a small stack evaluator (the I045 idea).
2. **Service**: one of the C numeric services (conversion, rationals, systems, roots, statistics).
3. **Table**: constants and lookup data (densities, element masses, conversion factors).
4. **Macro**: a fixed chain of other tools, for common multi-step tasks.

## 5. Training data, generated from the cards

Adding a tool should never need hand-written conversations.

1. **Single-tool rows.** For each card: its phrasings, filled with random argument values in valid ranges, plus
   paraphrases (Codex, within the plan's limits, or Claude-written under the 2026-11-12 override). The runtime
   evaluator computes every answer, so no row can teach a wrong result.
2. **Chain rows.** Compose cards whose output unit fits another card's input unit (area into cans, distance and
   time into speed into cost of fuel). The unit types make chains automatic and always well-typed.
3. **Out-of-scope rows.** Requests from categories with no tool (live data, opinions, essays, translation), and
   near misses: a real-looking formula request for a quantity no card computes. Label each with its reason token.
4. **Missing-input rows.** Take a single-tool row and delete one argument.
5. **Distractor rows.** Extra irrelevant numbers (dates, labels), so binding is learned, not guessed.
6. **Replay.** Keep a fixed share of the existing arithmetic and chat rows so earlier skills do not collapse (the
   arithmetic pivot cut general chat from 1.38 to 3.78 nats).

Releases: write cards, regenerate data, fine-tune from the current student, run the evaluation in section 6, ship
the library and weights together. A card added after the last fine-tune still works through the keyword shortlist
and copy constraint, but less reliably, until the next release.

## 6. Evaluation

Fresh rows only, never the 150-row eval. Report each separately, because a correct answer can hide a wrong tool
with the same numbers:

| Metric | Meaning |
|---|---|
| Tool choice | Right category and slot |
| Binding | Right number in each argument |
| Chain | All calls right and in a valid order |
| Answer | Final value and unit right |
| Out-of-scope recall | Out-of-scope requests that were refused |
| False refusals | In-scope requests that were refused. Weighted heavily: a refusal of a doable task is a failure |
| Missing-input recall | Requests with a missing argument that got `<ask>` instead of an invented value |
| Scaling curve | All of the above with 20, 100, 300 and 1,000 tools in the library |

The scaling curve is the key result: it shows how many tools this model size can choose among before tool choice
degrades, and whether the shortlist keeps it flat.

## 7. Risks

1. **Tool choice gets harder as the library grows.** With one tool and five operators, about 26 of 133 selection rows
   are still wrong, mostly operator and direction. The shortlist and the two-token id are the mitigations. The
   scaling curve measures whether they work.
2. **Chains compound errors.** Three calls at 90% each is 73% end to end (arithmetic). Macros (section 4) remove the
   commonest chains from the model's job.
3. **The 45-token reply cap.** A two-call chain with sentences is close to it. Answer-first replies (T045: answer-only
   72.5% vs long rationale 10%) and short templates keep it inside.
4. **Refusal calibration.** A model trained on many refusals can start refusing doable tasks. Track false refusals
   on every release.
5. **Vocabulary change.** New tokens force a tokenizer revision and retraining of embeddings. Do it once, with spare
   slots reserved for future categories.

## 8. Phases

| Phase | Work | Done when |
|---|---|---|
| T1 | First release: arithmetic and algebra (section 10) | Section 10.9 steps done, metrics in 10.8 reported |
| T1a | Tutor features and follow-ups (section 11, C1 and C4), added to the first release | Steps, check-my-work, practice and follow-up metrics in 11.3 reported |
| T1b | Card format, compiler, postfix evaluator in Python and C, keyword index | Cards round-trip; evaluator matches Python on all cards in CEmu |
| T1c | Calculator state and function analysis (section 11, C2 and C3) | Metrics in 11.3 reported |
| T1d | Formulas saved on the calculator (section 11, C5) | Matching accuracy in 11.3 reported |
| R1 | Research: mini programming language (section 11, C6) | Go or no-go from the pilot in 11.2 |
| T2 | Data generator for single-tool, out-of-scope, missing-input and distractor rows | Every generated answer re-verifies |
| T3 | Tokenizer revision with the new tokens, fine-tune from S3-T19b, constrained decoding for tool calls | Tool choice, binding and refusal metrics reported on fresh rows |
| T4 | Chains and macros | Chain accuracy reported |
| T5 | Scale the library to 100, then 300, then 1,000 tools | Scaling curve |
| T6 | C runtime port, CEmu goldens, then the device | Bit-exact goldens and timing |

## 9. What happens to existing work

- **Still needed:** the integer reference, packing, kernels, E048 decode mode, the C numeric services, and most items
  in `ECLIPSE_AI_IMPROVEMENTS.md`. Ideas that fit this scope directly: I042, I046, I049, I050, I061 to I070, I071,
  I121, I128, I131, I184, I191 to I202, I221 to I223.
- **Changes meaning:** the operator and direction work (E040 to E047) becomes "choose the right tool and argument
  order", the same problem at a larger scale.
- **Decided 2026-11-17:** general conversation stays (section 12). The style rules from `docs/STAGE3_CONTEXT.md`
  (neutral voice, no persona, about 85% STE) still apply unless changed.

## 10. First release: arithmetic and algebra (owner decision, 2026-11-17)

The first capabilities are basic arithmetic and algebra. Everything else in this file waits until this release
works. Checked on 2026-11-17: `tok_v1` already has single pieces for `x`, `y`, `=`, `^` and `.`; the current
`<calc>` evaluator is integer-only (signed 24-bit, truncating division, no powers); `calc/numeric_services` has
prototypes for rational add and multiply with cross-cancellation, decimal fixed point, a 2x2 system solver and
integer bisection, and no polynomial code.

### 10.1 Five tools, no new tokens

| Tool | Does | Example call |
|---|---|---|
| `calc` | Arithmetic: `+ - * / %`, parentheses, `^` with integer exponents, `sqrt`, decimals, fractions, `gcd`, `lcm`, `round` | `<calc>3/4+1/6</calc>` |
| `solve` | One equation in one unknown (linear or quadratic), or a system of 2 or 3 linear equations separated by `;` | `<calc>solve 2*x+5=17</calc>` |
| `expand` | Multiply out and collect a polynomial in one variable, degree at most 4 | `<calc>expand (x+2)*(x-3)</calc>` |
| `factor` | Factor a polynomial of degree at most 4 over the integers | `<calc>factor x^2-5*x+6</calc>` |
| `integrate` | Integral of a polynomial (degree at most 4, one variable): indefinite gives `...+C`, or definite with two numeric bounds (added 2026-11-17) | `<calc>integrate x^2,0,3</calc>` gives `9` |

The tool is chosen by a leading keyword inside the existing `<calc>` span, and the runtime dispatches on it. No new
special tokens, so the current tokenizer, embeddings and exporter stay as they are. The two-token
category/slot scheme in section 3 waits until the library grows past a handful of tools. Percentages need no tool:
"15% of 80" is `<calc>0.15*80</calc>`.

The solver works out the type itself (degree 1, degree 2, number of equations). The model only has to write the
equation, not choose between "linear" and "quadratic". Fewer tools means an easier choice.

### 10.2 Who does what

| Input | Example | Path |
|---|---|---|
| Typed math | `solve x^2-5x+6=0`, `(x+2)(x-3)`, `3/4+1/6` | Deterministic front end recognizes it and calls the tool directly. No model choice. The model, or a template, writes the reply sentence |
| Word problem | "a number doubled plus 5 is 17. what is it" | The model translates words into the call. This is the model's real job in v1 |
| Out of scope | "differentiate x^2", "solve x/(x-1)=3" | The model emits the refusal (section 2d) with a reason |

Worked examples (expected outputs, written by hand):

```
user: a number doubled plus 5 is 17. what is the number
bot:  <calc>solve 2*x+5=17</calc> x=6. The number is 6.

user: the length of a rectangle is 3 more than its width and the area is 40. find the width
bot:  <calc>solve x*(x+3)=40</calc> x=5 or x=-8. The width is 5.

user: two numbers add to 30 and differ by 4
bot:  <calc>solve x+y=30;x-y=4</calc> x=17, y=13. The numbers are 17 and 13.

user: solve x^2-5x+6=0                 (typed math: front end calls the tool, no model choice)
bot:  x=2 or x=3.
```

The rectangle example shows a case the tool cannot settle alone: both roots are correct algebra, but only the
positive one is a width. The model's reply must pick the one that fits the question. Train on such cases
explicitly.

### 10.3 The decode constraint, extended

Inside a `<calc>` span the allowed tokens become: the four keywords (only at the start of the span), numbers from
the context and the constant list (as in E048), `+ - * / ^ ( ) . %`, `sqrt`, `x`, `y`, `z`, `=`, `;`, `,` and
`</calc>`. A small grammar adds: at most one `=` per equation, `x`/`y`/`z` only in `solve`, `expand` and `factor`
calls, and balanced parentheses. The worst-case candidate set grows from 18 to about 30 single-character tokens
plus the keyword pieces.

### 10.4 Runtime math (Python reference first, then C, bit-exact)

1. **Rationals everywhere.** Numerator and denominator, reduced with gcd, cross-cancelled before multiplying
   (extends the existing prototype). Overflow returns `ERR`, as today.
2. **Powers and roots.** `^` with small integer exponents. `sqrt` exact when the argument is a perfect square of a
   rational, otherwise a decimal with a fixed number of digits.
3. **Polynomial type.** One variable, degree at most 4, five rational coefficients. The parser turns an expression
   into this form, which directly gives `expand`.
4. **Solving.** Degree 1: one division. Degree 2: discriminant; exact roots when it is a perfect square, otherwise
   `(-b ± sqrt(d))/2a` shown in root form and as decimals; negative discriminant gives "no real solution". Degree 3
   or 4: rational roots by the rational root test, then the remaining quadratic; anything left is out of scope in
   v1. Identities and contradictions give "every x works" and "no solution".
5. **Systems.** 2x2 by Cramer's rule (prototype exists), 3x3 by fraction-free elimination. Singular systems report
   "no unique solution".
6. **Factoring.** Rational roots give linear factors, the remainder stays as a quadratic factor.

Estimate (not measured): a few KB of C, no archive data. This is all "built-in service" tooling, so the
per-tool storage of section 4 does not apply.

### 10.5 Out of scope in v1 (refused with a reason)

Derivatives and integrals beyond polynomials (`sin`, `1/x`, `sqrt`, `e^x`), inequalities, absolute value equations, variables in denominators, roots or exponents, polynomials of
degree above 4, cubics and quartics without rational roots, more than three unknowns, complex numbers, matrices
beyond solving systems, statistics, trigonometry. Several of these are natural v1.1 tools. Listing them now gives
the refusal training set real near misses.

### 10.6 Training data

1. Word-problem templates with random coefficients, chosen so the answers are integers or simple fractions. Every
   row is solved by the reference solver, so no wrong answer can be taught.
2. Typed-math prompts, so the model handles them too if the front end misses one.
3. Equivalent forms counted as correct: `2*x+5=17` and `5+2*x=17` are the same equation. Scoring checks
   equivalence by solving, not by string match.
4. Out-of-scope near misses from 10.5 with their reason tokens, and missing-information rows.
5. Replay of the current arithmetic rows, so the 107/133 shipped-mode baseline is not lost, and a fixed share of
   general conversation rows (section 12).
6. Phrasing arms through Codex (plan limits) or Claude-written text (allowed by the 2026-11-12 override).

### 10.7 What carries over from the arithmetic work

The E048 decode mode, result injection, the S3-T19b checkpoint as the starting point, and the open operator and
direction problem, which now appears as "write the right equation". Unit conversion already scores 40/40 on the
selection rows and can stay as a capability at no extra cost.

### 10.8 Evaluation (fresh rows only)

| Metric | Meaning |
|---|---|
| Translation | The written call is equivalent to the gold equation or expression |
| Answer | Final value right, including picking the meaningful root |
| Typed-math path | Front-end detection rate and its answer accuracy |
| Refusal recall and false refusals | As in section 6 |
| By category | Arithmetic, linear, quadratic, systems, expand, factor |
| General language | Section 12.3 |

### 10.9 Steps

1. Python reference: rationals, powers and roots, polynomial parser, `solve`, `expand`, `factor`, keyword dispatch,
   extended constraint, typed-math detector. Golden vectors for each.
2. Data generator for 10.6, with every answer re-verified.
3. Fine-tune from S3-T19b with the current tokenizer, shipped decode mode with the extended constraint.
4. Evaluate per 10.8 on fresh rows.
5. Port the solver to C, check against the golden vectors in CEmu, then the full runtime.

**Status 2026-11-17: step 1 done, `[host-int]` only.** Reference tools in `reference/stage3_tool_math.py`,
`reference/stage3_tools.py` and `reference/stage3_tool_constraint.py`; contract in `docs/stage3_tools_v1.md`;
475 golden cases in `golden/stage3_tools/vectors.json`; 191 tests pass. Choices made while building that differ
from the text above:

- Values are exact rationals with 32-bit numerator and denominator, not 24-bit. Approximations and fraction
  arithmetic need the room, and the tools run once per answer, so speed does not matter.
- Division is exact (`7/2` is `3.5`). The old `<calc>` truncated, so all training data must be regenerated with the
  new evaluator.
- Exact results are shown as fractions only when the denominator is at most 100 and the input had no decimal
  (`2/3`); otherwise as rounded decimals (at most 6 places and 8 significant digits), flagged approximate.
  Irrational roots are shown as decimals, with the exact radical form (`(5-sqrt(13))/2`) kept in the result details
  for a later "show steps" mode.
- A value too big for 32-bit fractions falls back to a rounded decimal, flagged approximate, instead of `ERR`
  (`1000*1.05^14` shows `1979.9316`). Only magnitudes above about 2.1 billion are `ERR`. Irrational values are kept
  to 9 places internally.
- `factor` also does whole numbers (`factor 12` gives `2^2*3`) and splits quartics into two quadratics.
- The decode constraint allows the constants 0 to 10 (algebra needs "doubled" and "squared"). That reopens the
  `8*3` vs `8*32` cut-short risk, which the runtime's token choice has to handle.
- Not yet wired into `reference/stage3_chat_runtime.py`, so the shipped E048 mode and its goldens are unchanged.

**Status 2026-11-17 (later): step 2 started with the locked test set.** 654 fresh rows in
`golden/stage3_toolset/test_v2.jsonl`, built before any training data, verified against the reference tools and an
independent oracle; details, rules for the data generator and open decisions in `docs/STAGE3_TOOL_TESTSET.md`.
Findings that touch this plan: 3-equation systems barely fit the 45-token reply cap, so system rows use terse tails
(section 10.2 examples are too long for the cap); the S3-TM01 detector reaches 113 of 120 typed rows on fresh rows
and should be merged; 17 refusal rows look like typed math, so the runtime must map UNSUPPORTED to the refusal reply.

## 11. Capabilities beyond tool calls (owner decision, 2026-11-17)

Six capabilities, added to the plan as ideas with a release slot each. Nothing here is built. The ratings in 11.1
are judgments, not measurements. A seventh idea from the same discussion (two linked calculators splitting one
model) is not in the plan.

### 11.1 Overview

| # | Capability | Capability gain | Extra model load | Effort | Risk | Release slot |
|---|---|---|---|---|---|---|
| C1 | Tutor: show steps, check my work, practice | High | None | Low, reuses the solver | Low | First release (T1a) |
| C2 | Reads calculator state (lists, `Y=` functions, `Ans`, matrices) | High | Small | Medium | Low | Second release (T1c) |
| C3 | Function analysis and graphing | Medium-high | Small | Low-medium | Low | Second release (T1c) |
| C4 | Follow-ups on earlier answers | Medium | Small | Low | Low | First release (T1a) |
| C5 | Teach formulas on the calculator | Medium | None | Low | Medium (matching reliability) | After T1b (T1d) |
| C6 | Mini programming language | Very high | Large | High | High | Research track (R1) |

Order of work: C1 and C4 come almost free with the step-1 solver, so they join the arithmetic and algebra release.
C2 and C3 make the second release. C5 needs the tool-card format (T1b). C6 is a research bet with a go/no-go pilot.

### 11.2 Each capability

**C1. Tutor: show steps, check my work, practice.** Extra model load: none.

```
user: solve 2x+5=17, show steps
bot:  2x + 5 = 17
      2x = 12        subtract 5 from both sides
      x = 6          divide both sides by 2

user: check: 3x-4=11 -> 3x=7 -> x=7/3
bot:  Step 2 is wrong. 3x-4=11 gives 3x=15, not 3x=7.

user: practice linear equations
bot:  Solve 4x-3=13.        (user answers 4 -> "Correct." Next problem is a little harder.)
```

- **Show steps:** the solver records each step it takes. Linear: move constants, then divide. Quadratic: factor,
  or apply the formula. The step-1 result details already keep the exact root forms. Step labels are fixed
  templates, so the steps are always right and cost no model tokens.
- **Check my work:** split the user's lines on `->` (or newlines), solve each line with the step-1 solver, and
  report the first line whose solution set differs from the line before. Exact, no model guessing. Also works for
  arithmetic chains: each line's value must equal the previous one.
- **Practice:** the step-2 data generator runs on the calculator in a small form: templates plus seeded random
  coefficients, answers checked by the solver. Difficulty goes up after correct answers and down after wrong ones.
- **Model's job:** recognize the request ("show steps", "check", "practice") and pick the mode. Typed requests can
  use the typed-math detector plus three keywords, so often no model step is needed.
- **Needs:** a step recorder in the solver (Python reference first, then C), a line-by-line checker, an on-device
  problem generator, and templates.

**C2. Reads calculator state.** Extra model load: small (a short context summary).

```
user: fit a line to my data                     (values invented)
bot:  <calc>linreg L1,L2</calc> y=2.1x+0.4. The line is y = 2.1x + 0.4.

user: where does my graph cross zero
bot:  <calc>roots Y1</calc> x=-1.5 or x=2. It crosses at x = -1.5 and x = 2.
```

- Before the prompt, the runtime adds a short summary of what the user has: for example `L1: 12 numbers;
  L2: 12 numbers; Y1: x^2-0.5x-3; Ans: 42`. The model treats it like prompt text, and its numbers and names become
  legal under the decode constraint.
- New calls: `linreg`, `mean`, `median`, `stdev` on lists; `roots`, `value`, `min`, `max` on `Y1` to `Y9`;
  `Ans` as an operand.
- **Needs:** reading OS variables from C (lists, equations, `Ans`, matrices) through the CE toolchain. Converting
  TI-OS floating-point values to the tool's rationals, a summary format, and a token budget for the summary (it
  competes with the 128-token context). Reading only, at first. Writing back (storing results) is later and needs
  care not to damage user data.
- **Risk:** low. The summary is plain text, and the tools that use it are exact.

**C3. Function analysis and graphing.** Extra model load: small.

```
user: analyze f(x)=x^2-4x+3
bot:  roots x=1 or x=3; vertex (2,-1); minimum -1; y-intercept 3; decreasing for x<2, increasing for x>2.
user: graph it
      (draws the curve with the roots and vertex marked)
```

- New calls: `roots f`, `vertex f`, `extrema f`, `value f at a`, `intercepts f`, `graph f`. For polynomials up to
  degree 4, derivatives are exact (polynomial derivative), so turning points come from `solve f'=0`. Integrals of
  polynomials are exact too, which gives basic calculus nearly free (currently out of scope in 10.5).
- Graphing draws with `graphx` into the chat screen or writes `Y1` and calls the OS graph screen. The OS route
  overlaps with C2 writing to calculator state.
- **Needs:** derivative and integral of the step-1 polynomial type; the existing bisection prototype for
  non-polynomial cases later; a plot routine.

**C4. Follow-ups on earlier answers.** Extra model load: small.

```
user: solve 2x+5=17          -> x=6
user: now with 23 instead     -> <calc>solve 2*x+5=23</calc> x=9
user: what is that squared    -> <calc>9^2</calc> 81
```

- The runtime keeps a small table of the last few calls and results (about 5 entries). "Instead", "that", "the
  answer", "again with" refer to it. The previous call text and result stay in the context, so the decode
  constraint already allows their numbers.
- **Needs:** training rows that cover follow-ups (step-2 generator: chains of 2 to 3 turns), and a rule for how
  many earlier turns stay in the 128-token window. Related: improvements file I048.
- **Risk:** low. Wrong references show up as wrong numbers, and the evaluation catches those.

**C5. Teach formulas on the calculator.** Extra model load: none.

```
user: save: bmi is weight divided by height squared
bot:  Saved bmi(weight, height) = weight / height^2.
later:
user: bmi for weight 70 and height 1.75
bot:  <calc>bmi 70,1.75</calc> 22.857143
```

Resolved 2026-11-17: 70 / 1.75^2 is exactly 160/7. The tools now show decimals whenever the input had a decimal
number, so this prints `22.857143` (`docs/stage3_tools_v1.md` section 3). Whole-number input keeps fractions
(`2/3`). A card may still want its own output form later; not needed yet.

- A deterministic parser turns "NAME is EXPRESSION IN WORDS" (or `NAME(a,b)=a/b^2`) into a tool card (section 4).
  At about 12 to 16 bytes per card (estimate), it is stored in an archive AppVar.
- The model was not trained on these names. They are found by name and keyword match, then the call is written by
  copying the name from the context. Matching reliability is the risk, so measure it separately from the trained
  tools.
- **Needs:** the card format (T1b), a words-to-expression parser for definitions, and a safe AppVar writer.

**C6. Mini programming language.** Extra model load: large.

```
user: how many years until $1000 doubles at 5% interest
bot:  <prog>m=1000;n=0;while m<2000:m=m*1.05;n=n+1</prog> 15. It takes 15 years.
```

- Covers questions no fixed library can: "keep going until", "try each", "find the smallest n". A small
  interpreter runs the program with a step limit and the exact number rules of `docs/stage3_tools_v1.md`.
- **Risk:** writing correct loops is hard for a 4.4M-parameter model. Start with a few fixed patterns ("repeat
  until", "smallest n such that", "sum for i from a to b") that the generator can produce with verified answers.
- **Number limit, resolved 2026-11-17:** `1000*1.05^14` used to be `ERR`, because 1.05 is exactly 21/20 and 21^14
  does not fit in 32 bits. The tools now fall back to rounded decimals when a fraction overflows, flagged
  approximate, so it shows `1979.9316` (true value 1979.93159944), and monthly compounding over 60 months shows
  `1283.3587` (true 1283.35868). See `docs/stage3_tools_v1.md` section 2.
- **Pilot (go/no-go):** a few hundred generated pattern problems, a short fine-tune, then program accuracy on fresh
  rows. Continue only if the model writes correct programs for most single-pattern problems. The threshold is to be
  set before the run.

### 11.3 Evaluation additions (fresh rows only)

| Capability | Metric |
|---|---|
| C1 show steps | Every step valid (checked by the solver), step count, screen lines used |
| C1 check my work | First wrong line found, on generated work with one planted error; false alarms on correct work |
| C1 practice | Generated problems valid and solvable; difficulty steps behave as designed |
| C2 | Correct variable used; answer correct; summary token cost |
| C3 | Roots, vertex and extrema correct; plot matches the function |
| C4 | Follow-up resolved to the right earlier call; answer correct |
| C5 | Saved formula parsed correctly; later calls matched to the right formula; false matches |
| C6 | Program runs within the step limit; answer correct; by pattern |

## 12. General language skills (owner decision, 2026-11-17)

The model keeps ordinary conversation: if the user says hi, it says hi back. This needs deliberate work. The
arithmetic pivot (E036) trained on math rows only, and the held-out general-chat loss went from 1.38 to 3.78 nats.

### 12.1 What it covers

| Kind | Example | Reply |
|---|---|---|
| Greetings, thanks, goodbyes | "hi", "thanks", "bye" | "Hi. How can I help?" |
| About itself | "what can you do", "who are you" | Short fixed facts: arithmetic, algebra, unit conversion, and later the tool library |
| Mixed turns | "hi, can you solve 2x+5=17" | Greets, then makes the tool call |
| Conversation repair | "what?", "I meant 23 not 32" | Restates the request, or redoes the call with the correction (links to C4 follow-ups) |
| Questions it cannot answer | "who won the game last night" | The out-of-scope reply (section 2d), never an invented answer |
| Factual questions | "what is the capital of peru" | A short answer (decision below) |

Decision 2026-11-17 (owner): factual questions get answered. The earlier plan was to refuse them, because a 4.4M-parameter
model asked open factual questions produces confident wrong answers. That risk is accepted, and the locked test set
(`docs/STAGE3_TOOL_TESTSET.md`, category fact_question) measures how often the answers are right so the cost is known.
Time-sensitive facts (current office holders, scores, weather) stay out of scope, since a fixed model goes stale; they
are refused as LIVE. A stored definitions dictionary (improvements file I121) can still add checked facts later.

### 12.2 How it is kept

1. **Fixed mix.** Every training batch keeps a set share of general conversation rows next to math and tool rows.
   Start at 20 to 30% and tune it on fresh rows. The arithmetic pivot is the evidence that without it the skill is
   lost.
2. **More conversation data.** 428 chat conversations exist today. Add a few hundred short rows for greetings,
   thanks, "what can you do", mixed turns and repair turns. The step-2 generator cannot write these, so they come
   from Codex (within the plan's limits) or Claude-written text (2026-11-12 override). Every batch is labelled in
   its manifest, as before.
3. **No tool calls on chit-chat.** Include conversation rows that contain numbers ("hi, I'm in grade 9", "I have 2
   questions"), so the model learns that a number alone does not mean math.
4. **Fallback if the skills compete.** If math and conversation keep hurting each other in one 4.4M model, use a
   shared conversation backbone with small low-rank math deltas (improvements file I225).

### 12.3 Evaluation

| Metric | Target |
|---|---|
| Held-out general-chat bot-token loss (45 conversations) | Not above the 3.858 no-regression limit; aim back toward the pre-pivot 1.38 |
| Social turns answered appropriately | Greetings, thanks and "what can you do" get a fitting short reply |
| False tool calls | Conversation turns that produce `<calc>`; should be near zero |
| False refusals on conversation | Greetings or thanks that get the out-of-scope reply; should be near zero |
| Mixed turns | Both parts handled: the greeting and a correct tool call |

## Status update 2026-11-18: step 2 generator and merges

- TM01 typed-math detector merged into `reference/stage3_tools.py`. On the locked test set it recognizes 120 of 120 typed rows with 0 false grabs on the non-typed rows (was 78 of 120 before the merge). It now also handles "what is x if ...", a trailing "completely", polite prefixes, dates and phone numbers (not math), "15% of N", "square root of N" and spoken operators.
- TC01 rule merged into `reference/stage3_tool_constraint.py`: unit constants (12, 60, 24, 365, 5280, 1000, 100, 16, 36, 168, 3600) are allowed only when the context has a matching unit word, and `ToolSpanConstraint.select_token` prefers extending a typed number (`8*32` over `8*3`). The +6.0 `EXTENSION_BONUS` was tuned on simulated logits (126 of 126 on the experiment's evaluator) and must be retuned on the trained model's real scores.
- `tools/build_stage3_tool_train.py` writes `datasets/stage3_tool_train/train_v1.jsonl` (git-ignored): about 12.2k generated rows from the non-held-out templates, plus replay of the 2,569 arithmetic rows and 211 chat rows. Rows are dropped if their first user turn, whole conversation, or tool call hash is in the locked test set. All tool rows are checked against the reference tools and the independent oracle and fit the 45-token reply and 120-token context caps.
- Known gaps: chat is only about 5% of the mix (target 20 to 30%) because the test-set chat templates have a small phrase space and saturate; refuse, ask and chat reply texts are placeholders; all generated rows use the `ste` style; check_work rows are excluded until the line checker exists. Next data work is a wider pool of chat and factual rows.

## Status update 2026-11-18 (later): integrals added

`integrate` is the fifth tool (polynomials only, degree at most 4, one variable). `integrate x^3` gives `0.25x^4+C`;
`integrate x^2,0,3` gives `9`. Other integrands (`sin`, `1/x`, `sqrt`, `e^x`, degree 5 and up, several variables,
variable bounds) are UNSUPPORTED or SYNTAX and stay refused. Detector phrases: "integrate", "integral of",
"antiderivative of", "area under y=... from A to B", optional trailing `dx`. The span constraint allows the two
bound commas and keeps the bounds numeric. The old locked set test_v2 had integral refusals that became wrong, so
it is retired to `golden/stage3_toolset/retired_v2/`. test_v3 has 676 rows: only the three O02 rows changed (now
near misses) plus 22 new rows (21 typed integrals, one more near miss). Not done: the C port of `integrate`.

## Status update 2026-11-18 (latest): seven tools, A1-A5, test_v4, training data v1

- Tools are now seven: `calc` (no keyword), `solve`, `expand`, `fac`, `int`, `conv`, `at`. Long names `factor`, `integrate`,
  `convert`, `eval` still parse but the decode grammar allows only the short keywords. Full contract: `docs/stage3_tools_v1.md`
  sections 5.1 and 5.2.
- A1 `ans` (previous single-number result), A2 implicit multiplication in keyword tools (calc keeps `*`), A3 try then refuse
  (the tool returns `ERR <tag>` or `no <tag>`, the model writes the refusal from the tag; behavior `tool_refuse`), A4 short
  keywords, A5 tool-side answer text so the result reads like the answer (`110.23113 lb`, `x=6`).
- `conv` now rounds to 6 places instead of failing on a huge exact ratio (`conv 50 kg lb`).
- Test set is `test_v4` (758 rows; v3 in `retired_v3/`). Training set `datasets/stage3_tool_train/train_v1.jsonl`: 15,897 rows
  (14,738 generated, 977 replay arithmetic, 182 replay chat), verified disjoint from the locked prompt and call hashes.
  Old replay rows were filtered: 208 whose result differs from the current tools, 1,384 in categories the new tools replace
  (unit conversion, reverse conversion, calc errors).
- Loader masks every injected result by re-running the reference tools; the 2,780 older rows encode identically.
- Still open: chat share is 4.4% (target 20-30%), refusal wording, check_work line checker, TC01 bonus retune on real logits,
  runtime wiring (`reference/stage3_chat_runtime.py`), eval helpers in `train/stage3_dataset.py`, C port.
