# Stage 3 v1 tools: contract for the calculator port

Written 2026-11-17. Scope: `docs/STAGE3_SCOPE_TOOL_USE.md` section 10. Reference code (the oracle):
`reference/stage3_tool_math.py`, `reference/stage3_tools.py`, `reference/stage3_tool_constraint.py`.
Golden vectors: `golden/stage3_tools/vectors.json` (475 cases), rebuilt by `python -m tools.build_stage3_tool_vectors`.
Tests: `tests/test_stage3_tools.py`, `tests/test_stage3_tool_constraint.py`. Status: `[host-int]` reference only.
No C code, no CEmu run, no training data yet.

The C port is correct when it reproduces every golden case exactly: same `code`, same `injected_text`, same
`approx` flag.

## 1. The call

The model writes the call between `<calc>` and `</calc>`. A leading keyword picks the tool; none means `calc`.

| Span | Tool | Injected after `</calc>` |
|---|---|---|
| `3/4+1/6` | calc | `11/12` |
| `solve 2*x+5=17` | solve | `x=6` |
| `expand (x+2)*(x-3)` | expand | `x^2-x-6` |
| `factor x^2-5*x+6` | factor | `(x-2)(x-3)` |

Dispatch: optional leading whitespace, then `solve`, `expand` or `factor` followed by whitespace or `(`. Anything
else is `calc`. `=` and `;` are only legal in `solve`.

Result codes and injected text:

| Code | Meaning | Injected |
|---|---|---|
| `OK` | result | the result text |
| `ERR` | invalid math: division by zero, a magnitude above `2^31 - 1`, `sqrt` of a negative, `0^0` | `ERR` |
| `SYNTAX` | not an expression of the grammar | `ERR` |
| `UNSUPPORTED` | valid math that v1 does not do | `UNSUPPORTED` |

## 2. Numbers

1. Every value is an exact rational `p/q`, `q > 0`, lowest terms.
2. **Range rule.** A value fits when `|p| <= 2^31 - 1` and `q <= 2^31 - 1`. Every primitive operation (add,
   subtract, multiply, divide) checks its *reduced* result.
3. **Overflow fallback.** A result that does not fit is rounded to the most decimal places, from 9 down to 0, whose
   scaled integer `n` satisfies `|n| <= 2^31 - 1`, half away from zero. The answer is then flagged approximate.
   Only a result whose magnitude is above `2^31 - 1` (no places fit) is `ERR`. Example: `1.05^14` is exactly
   `21^14/20^14`, which does not fit, so the power continues on rounded values and `1000*1.05^14` shows
   `1979.9316` (true value 1979.93159944). Values below `0.5e-9` round to `0` (`0.1^20` shows `0`, flagged
   approximate). The C code may compute the exact result any way it likes. What must match is the reduced result,
   the rounded result, or `ERR`. Literals that do not fit (`1234567.123456`) go through the same fallback.
4. Operations are checked in a fixed order, so rounding and `ERR` are deterministic:
   - polynomial add: terms of the right operand in canonical order (section 4), each added to the matching term;
   - polynomial multiply: for each term of the left operand in canonical order, for each term of the right, one
     checked multiply, then one checked add into the result term;
   - power `b^n`: start at 1 and multiply by `b` `|n|` times; for `n < 0`, one checked `1 / result`.
5. Literals: at most 9 integer digits and 6 decimal places, else `ERR`. `2.5` is exactly `5/2`.
6. **Irrational values.** `sqrt` of a non-square, `pi` and irrational quadratic roots are rounded to the most decimal
   places from 9 down to 0 that fit, to the nearest value, using exact comparisons only. `pi` is `3.14159265`
   (8 places). Any result that depends on one carries `approx = true`.
   - Rounding rule: `n` is the largest integer with `value >= (n - 1/2) / 10^k`. For `sqrt(v)` the comparison
     `sqrt(v) >= t` is `t <= 0 or t^2 <= v`. For a quadratic root `(-b + s*sqrt(D)) / 2a` with `a > 0`, let
     `u = 2*a*t + b`; then `root >= t` is `u <= 0 or D >= u^2` when `s = +1`, and `u <= 0 and D <= u^2` when
     `s = -1`. No floating point decides a digit.
   - Arithmetic on an approximate value is exact from then on (until a fallback rounds it again).

## 3. Number text

| Value | Text | approx |
|---|---|---|
| integer | `42`, `-3` | false |
| terminates within 6 places | `3.5`, `-0.07`, `0.25` | false |
| otherwise, denominator at most 100 and no decimal literal in the input | `1/3`, `11/12`, `126/37`, `1000/7` | false |
| otherwise (denominator above 100, or the input had a decimal such as `1.75`) | rounded, see below: `22.857143` for `70/1.75^2`, `0.007813` for 1/128 | true |
| approximate value (irrational or overflow fallback) | rounded, see below | true |

Rounded text: half away from zero, at most 6 decimal places and at most 8 significant digits (`1979.9316`,
`22.857143`, `0.340311`), fewer places if needed for 32 bits, trailing zeros removed. The 8-digit limit keeps the
text from showing digits the rounded arithmetic does not carry. Whether the input had a decimal literal is decided
per tool call: for `solve`, over all sides of all equations.

## 4. Expressions

Grammar (lowest precedence first):

```
expression := term (("+" | "-") term)*
term       := unary (("*" | "/" | "%") unary | <implicit> unary)*
unary      := "-" unary | "+" unary | power
power      := atom ("^" unary)?              right associative: 2^3^2 = 2^9; -2^2 = -4; 2^-1 = 1/2
atom       := number | variable | "pi" | function "(" expression ("," expression)* ")" | "(" expression ")"
```

- Implicit multiplication applies before a variable, function, `pi` or `(`: `2x`, `3(x+1)`, `(x+1)(x-1)`,
  `x(x+3)`. It has the same precedence as `*`, so `1/2x` is `(1/2)*x`. A number directly after a variable (`x2`)
  is `SYNTAX`.
- Words: a function name, `pi`, a single letter (a variable), or a run of `x`, `y`, `z` (`xy` is `x*y`). Any other
  word is `SYNTAX`. Case-insensitive.
- Functions: `sqrt(a)`, `abs(a)`, `gcd(a,b)`, `lcm(a,b)` (whole numbers, else `ERR`), `round(a)` and
  `round(a,k)` with `0 <= k <= 6`, half away from zero. Arguments must be constant, else `UNSUPPORTED`.
- `%` is the integer remainder with the sign of the dividend (as in the existing `<calc>` evaluator). Non-integers
  give `ERR`; variables give `UNSUPPORTED`.
- `^` needs a constant whole-number exponent with `|n| <= 64`; otherwise `UNSUPPORTED`. `0^n` with `n <= 0` is
  `ERR`.
- Values are polynomials with rational coefficients in any single-letter variables. Total degree above 4 is
  `UNSUPPORTED`. Division only by a non-zero constant: a variable in a denominator is `UNSUPPORTED`. Brackets
  nest at most 8 deep.
- Canonical term order (for checking order and for text): highest total degree first, then lexicographic over
  variables in alphabetical order, higher exponent of the earlier variable first: `x^2, xy, y^2, x, y, 1`.

## 5. The tools

**calc.** One expression with no variables (variables give `UNSUPPORTED`). Text by section 3.

**expand.** One expression. Text is the canonical polynomial. A coefficient of 1 is omitted, a decimal coefficient
is written as is (`0.5x`), a fraction coefficient in brackets (`(5/6)x`). The zero polynomial is `0`.

**factor.**
- A constant integer: prime factorization `2^2*3`, sign in front (`-2^2*3`). `0`, `1` and `-1` are returned as is.
  A non-integer constant is `UNSUPPORTED`.
- One variable, exact coefficients, degree at most 4 (otherwise `UNSUPPORTED`):
  1. Write the polynomial as `c * P`. `P` has integer coefficients with gcd 1 and a positive leading
     coefficient. `ERR` if the common denominator or a coefficient of `P` exceeds `2^31 - 1`.
  2. Rational roots, one at a time: root 0 first, then the smallest `±p/q` (`p` divides the constant term, `q` the
     leading coefficient) that is a root. Divide `P` by `(q x - p)` and repeat.
  3. If a degree-4 remainder is left, try to split it into integer quadratics `(a x^2 + b x + c)(d x^2 + e x + f)`.
     Search `a` over positive divisors of the leading coefficient (ascending) and `c` over signed divisors of the
     constant term (ascending), solving the 2x2 system for `b, e`. If that system is singular, search `b` from
     `-K` to `K` with `K = min(max |coefficient|, 4096)`. Take the first split found, the quadratic with the
     smaller ascending coefficient list first.
- Text: constant prefix (`""` for 1, `-` for -1, `2`, `(1/2)`), then the factor `x` for root 0, then linear
  factors by root ascending, then the remaining factors. A factor with multiplicity is written `(x-3)^2`. A single
  irreducible factor with no prefix has no brackets (`x^2+1`). Examples: `(x+3)(2x-1)`, `x(x+1)(x-1)`,
  `2(x+2)(x-2)`, `(x^2-2x+2)(x^2+2x+2)`.

**solve.** Equations separated by `;`, each `left=right`. One equation may omit `=` (meaning `= 0`). In a system,
each equation needs `=` (`SYNTAX` otherwise), and more than one `=` in an equation is `SYNTAX`. Variables are
every letter written, even one that cancels.

| Case | Method | Text |
|---|---|---|
| no variables | compare | `true` / `false` |
| 1 equation, 1 variable, degree 0 | | `every x` / `no solution` |
| 1 equation, 1 variable, degree 1 to 4 | rational roots as in factor; remaining quadratic by the root rule in section 2; a degree-4 remainder split as in factor; a cubic remainder or an unsplittable quartic remainder is `UNSUPPORTED` | `x=-8 or x=5`, roots ascending, repeats once; `no real solution` |
| 1 equation, several variables | | `UNSUPPORTED` |
| 2 or 3 equations, all linear, at most 3 unknowns | Gauss-Jordan: columns left to right in variable order, the first non-zero pivot in row order, pivot row divided by the pivot, then every other row reduced, each step a checked operation | `x=17, y=13`; `no solution`; `infinitely many solutions` |
| non-linear system, more than 3 equations or unknowns | | `UNSUPPORTED` |

### 5.1 Added 2026-11-18: integrate, convert, evaluate

**int** (long form `integrate`). `int EXPR` or `int EXPR,LOW,HIGH`. One variable, polynomial degree at most 4
(after integration at most 5, shown as `0.25x^4+C`; a fraction coefficient above 100 denominator is a 6 place
decimal). Indefinite: text is the antiderivative plus `+C`. Definite: the exact value by the display rules of
section 3. A variable in a denominator is `no denominator`; degree above 4 is `no degree`.

**conv** (long form `convert`). `conv VALUE FROM TO`, units are short lowercase symbols (`in ft yd mi cm m km oz lb
kg g gal qt pt cup l ml mph kph s min h day yr f c k` and aliases in `UNIT_ALIASES`). Both units must be the same
kind (`ERR units`), unknown unit `ERR unit`. The exact ratio is rounded half away from zero to 6 places and the
text is `VALUE UNIT` (`110.23113 lb`). Temperatures use the affine formulas. A result outside the 32-bit range is
`ERR range`.

**at** (long form `eval`). `at EXPR,x=VALUE[,y=VALUE]` at most 3 assignments. A missing assignment is `ERR values`,
a non-numeric value `no values`. Text by section 3.

### 5.2 Failure text, `ans`, canonical call

- Every failure is injected as `ERR <tag>` (the call was wrong or the operation is undefined) or `no <tag>` (the tool
  does not do this). Tags: zero, root, range, whole, places, trig, log, exponent, denominator, radical, abs, degree,
  irrational, unknowns, nonlinear, equations, variables, decimal, bounds, unit, units, values, ans, syntax, input,
  other. The model reads the tag and writes the refusal reason ("try then refuse").
- `ans` is the previous result when it was a single number (calc, definite integral, conv, at, or a solve with one
  root). Otherwise `ERR ans`. It is substituted as `(n)` or `(p/q)`, or as the 6 place text when approximate, so
  `ans^2` after `sqrt(2)` uses 1.414214.
- Implicit multiplication is the trained form in every tool except plain calc: `2x`, `x(x+3)`, `(x+1)(x-2)`, `xy`.
  Plain calc keeps `*`. Short keywords are `solve expand fac int conv at`; the long names still parse.
  `canonical_call` gives the one exact text the model is trained to write.

## 6. Decode constraint (`reference/stage3_tool_constraint.py`)

A character-level rule, so it works for any `tok_v1` segmentation (`▁` is a space). Inside `<calc>`, a token is
allowed when the span text plus the token text is still a prefix of a valid span. `</calc>` is allowed when the
text is a complete valid span. The model's grammar is stricter than the tool parser:

- an optional single leading space, then a keyword plus exactly one space, or a calc expression; no other spaces;
- multiplication is `*` in plain calc and implicit in keyword tools (section 5.2); `x`, `y`, `z` only after a keyword; `ans` only when a previous number exists; `int` takes 0 or 2 bounds; at most 3 `at` assignments;
- at most one unary minus in a row, bracket depth at most 4, function arity checked, `=` once per equation, `;`
  only after an equation with `=`, at most 3 equations;
- every number literal must be a number from the context (whole decimals like `1.75` and every digit run) or a
  constant: the E048 unit constants, `0` to `10`, and `0.5`.

Allowing `0` to `10` as constants is needed for algebra ("doubled" is `2*x`, "squared" is `^2`). It reopens part of
the copy problem that E048 closed: a typed `32` can now be cut short to the constant `3`. The runtime's choice
among allowed tokens must prefer extending a typed number. That is not decided here yet.

## 7. Typed-math detector (`detect_typed_math`)

Lowercase; replace `× ÷ − ² ³ √`; strip `?`, `.`, `!` at the end and `please`. Strip one leading phrase: `solve`,
`solve for x`, `find x`, `expand`, `multiply out`, `simplify`, `factor`, `factorise`, `factorize`, `what is`,
`what's`, `calculate`, `compute`, `evaluate`, `work out`. The rest must parse (only `SYNTAX` rejects; `ERR` and
`UNSUPPORTED` still count as math) and must contain an operator or a function call, or follow `solve`, `expand`
or `factor`. Tool: the keyword's, else `solve` if there is `=`, else `expand` if there are variables, else `calc`.
Detected prompts skip the model's tool choice. Word problems ("a number doubled plus 5 is 17") are not detected
and go to the model.

## 8. Differences from the plan and from the old `<calc>`

- **32-bit range instead of 24-bit.** Approximations and fraction arithmetic need the room (`sqrt(1000)` at 6
  places needs a 32-bit numerator). The tools run once per answer, so slow 32-bit operations on the eZ80 do not
  matter.
- **Overflow is a fallback, not an error.** The first version returned `ERR` for any value that did not fit, so
  `1000*1.05^14` failed. Since 2026-11-17 such values become rounded decimals (section 2, item 3).
- **Decimal input means decimal output.** The first version showed `70/1.75^2` as `160/7`. It now shows
  `22.857143` (section 3).
- **Division is exact.** The old evaluator truncated (`7/2 = 3`). The new `calc` gives `3.5`. Training data must be
  regenerated with the new evaluator; the E048 baseline (107/133) was scored with the old one.
- **Root display.** Irrational roots are shown as decimals only, to save reply tokens. The exact form
  `(5±sqrt(13))/2` is available in the result details for a later "show steps" mode.

## 9. Open items for the C port

1. Root testing evaluates degree-4 integer polynomials at `p/q` with 31-bit `p` and `q`. That needs exact wide
   arithmetic (about 128 bits), or a modular pre-check followed by an exact check.
2. The irrational-root rounding compares `D` with `u^2`, where `u` is a 32-bit rational. That also needs wide
   products.
3. The overflow fallback must round the exact sum or product of two 32-bit rationals. Products fit 64 bits, but
   `a/b + c/d` needs `a*d + b*c` (up to 63 bits plus a carry) and `b*d` (62 bits). Use 128-bit or careful 64-bit
   arithmetic.
4. The divisor enumeration for the rational root test is at most about 46,000 trial divisions per coefficient.
   That is fine once per answer, but should be timed in CEmu.
5. In a linear system, a fallback rounding during elimination can make a near-singular system look consistent or
   inconsistent. The result is flagged approximate. A stricter rule (report `UNSUPPORTED` when elimination rounds)
   is possible if it matters.
6. Convert needs a 6 place round of a 64 bit ratio (section 5.1), and `ans` needs the previous result kept as a rational.
7. Not yet wired into `reference/stage3_chat_runtime.py`. The shipped E048 decode mode and goldens are unchanged.
