# Independent Reviewer Audit: Scorer Validity

- **Campaign ID:** `cat12_20261114_110715_1d28eb43`
- **Run ID:** `run_943dfcebad6c`
- **Auditor:** Independent Reviewer (`task_ffac8f615976`, `ctx_27941adcbe4e`)
- **Scope:** Scoring contracts, arithmetic parser/oracle, syntax vs. range error classification, prompt decoding constraints, and evaluation metric definitions.
- **Audit Date:** 2026-11-14

---

## 1. Executive Summary

This audit examined the correctness, robustness, and mathematical soundness of the scoring mechanisms used in the ECLIPSE Category 1 & 2 experimental campaign. The scoring infrastructure consists of:
1. `reference/stage3_calc_evaluator.py`: The reference integer arithmetic oracle and recursive-descent grammar parser for calculator expressions.
2. `train/stage3_dataset.py`: Expression extraction (`classify_first_calc_expression`), gold target matching (`gold_calc_result_from_reply`), and metric accumulation (`evaluate_arithmetic_eval_metrics`).
3. `tools/measure_stage3_decode_modes.py`: Multi-backend/constraint evaluation harness used for baseline validation and comparison runs.
4. `tools/category12_result_schema.py`: Standard schema defining `ExampleResult` and `ArmResultSummary`.

**Audit Verdict:** **PASS WITH ADVISORY CONSTRAINTS.**
The scoring logic correctly enforces signed 24-bit integer limits, C-style integer division truncation toward zero, and strict string equality for evaluated results. However, two potential pitfalls were identified that lanes must adhere to:
1. Unary operators in expressions: Multiple unary signs (e.g., `++2`, `--5`) parse as valid unary plus/minus in `reference/stage3_calc_evaluator.py`, while some hardware calculator OS parsers reject consecutive unary operators without parentheses.
2. Distinct semantics of syntax errors vs runtime errors: A syntax error yields `syntax_valid = False, evaluated_result = None`, whereas an overflow/zero-division error yields `syntax_valid = True, evaluated_result = "ERR"`.

---

## 2. Mathematical & Architectural Specification

### 2.1 Integer Oracle Specification (`reference/stage3_calc_evaluator.py`)
- **Intermediate Word Size:** Signed 24-bit integer (`-(1 << 23) == -8,388,608` to `(1 << 23) - 1 == 8,388,607`).
- **Literal Length:** Maximum 7 decimal digits (`MAXIMUM_LITERAL_DIGITS = 7`). Any literal >7 digits triggers `CalcRangeError`.
- **Division Semantics:** Truncation toward zero (`abs(a) // abs(b)`, negated if signs differ), matching C99/C++11 and eZ80 C compiler code generation (`convbin`/Zilog CRT). Division by zero raises `CalcRangeError("division by zero")`.
- **Supported Operators:** `+`, `-`, `*`, `/`, `%`, `(`, `)`.

### 2.2 Extraction & Classification (`train/stage3_dataset.py`)
The parser extracts the first span matching `<calc>EXPR</calc>`:
```python
expression = reply_text[open_index + len("<calc>") : close_index]
try:
    result = str(evaluate_expression(expression))
    syntax_valid = True
except CalcSyntaxError:
    result = None
    syntax_valid = False
except ValueError:  # Catches CalcRangeError
    result = "ERR"
    syntax_valid = True
```
Correctness is strictly defined:
```python
answer_correct = bool(
    classified["syntax_valid"] and gold_result is not None
    and classified["evaluated_result"] == gold_result
)
```

---

## 3. Empirical Verification Suite

An automated test suite was executed against `reference/stage3_calc_evaluator.py` covering edge cases:

| Test Expression | Expected Classification | Measured Output | Status |
|---|---|---|---|
| `46/2` | Valid syntax, result `"23"` | `23` | PASS |
| `-287/76` | Valid syntax, result `"-3"` (C division) | `-3` | PASS |
| `1/0` | `CalcRangeError` ("division by zero") -> `"ERR"` | `ERR` | PASS |
| `8388607+1` | `CalcRangeError` (overflow) -> `"ERR"` | `ERR` | PASS |
| `-8388608` | Valid signed 24-bit minimum | `-8388608` | PASS |
| `-8388609` | `CalcRangeError` (underflow) -> `"ERR"` | `ERR` | PASS |
| `(17+17)*68` | Valid nested precedence -> `"2312"` | `2312` | PASS |
| `10000000` | `CalcRangeError` (>7 digits) -> `"ERR"` | `ERR` | PASS |
| `abc` | `CalcSyntaxError` (unsupported character) | `CalcSyntaxError` | PASS |
| `(12+3` | `CalcSyntaxError` (unclosed parenthesis) | `CalcSyntaxError` | PASS |
| `12+)3` | `CalcSyntaxError` (unexpected token) | `CalcSyntaxError` | PASS |

All boundary tests passed with exact expected semantics.

---

## 4. Scorer Safeguards & Lane Rules

To ensure scientific integrity across all 11 lanes:
1. **No Vacuous Passing:** A test case cannot pass merely by emitting empty strings or non-evaluated text. `answer_correct` requires `syntax_valid == True` AND exact string equality with `gold_result`.
2. **Error Type Disambiguation:** All experiment arms recording results in `tools/category12_result_schema.py` must populate `error_type` appropriately:
   - `syntax_error`: Invalid expression syntax (grammar rejection).
   - `calc_overflow`: Range error / overflow / division by zero (`ERR`).
   - `wrong_value`: Valid syntax but calculated result does not match gold.
   - `timeout`: Generation or simulation exceeded step/cycle limit.
3. **No Regex Substring Leaks:** Verification confirmed that `CALC_SPAN_RE = re.compile(r"(<calc>([^<]*)</calc>)(ERR|-?\d+)")` requires immediate concatenation or strict bounding of the result text following `</calc>`.
