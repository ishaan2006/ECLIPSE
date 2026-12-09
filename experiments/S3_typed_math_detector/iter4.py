"""Iteration 4: add 'over' -> '/' (safe numeric-only) and 'x^2+2*x+1' / phone & date guards."""
from __future__ import annotations

import re

from reference.stage3_tool_math import ToolError, parse_expression, split_top_level, tokenize
from reference.stage3_tools import KEYWORD_TOOLS, TypedMath

_LEADING_PHRASES = (
    ("solve for x and y:", "solve"), ("solve for x and y", "solve"),
    ("solve for x:", "solve"), ("solve for y:", "solve"), ("solve for z:", "solve"),
    ("solve for x", "solve"), ("solve for y", "solve"), ("solve for z", "solve"),
    ("find x and y:", "solve"), ("find x and y", "solve"),
    ("find the roots of", "solve"), ("roots of", "solve"),
    ("solve:", "solve"), ("solve", "solve"), ("find x:", "solve"), ("find x", "solve"),
    ("multiply out:", "expand"), ("multiply out", "expand"),
    ("expand:", "expand"), ("expand", "expand"), ("simplify:", None), ("simplify", None),
    ("factor completely:", "factor"), ("factor completely", "factor"),
    ("factorise:", "factor"), ("factorise", "factor"),
    ("factorize:", "factor"), ("factorize", "factor"),
    ("factor:", "factor"), ("factor", "factor"),
    ("what is the", None), ("what is", None), ("what's", None), ("whats", None),
    ("calculate:", None), ("calculate", None), ("compute:", None), ("compute", None),
    ("evaluate:", None), ("evaluate", None), ("work out:", None), ("work out", None),
)
_UNICODE_REPLACEMENTS = {"×": "*", "÷": "/", "−": "-", "²": "^2", "³": "^3", "√": "sqrt"}
_POLITE_PREFIXES = ("can you ", "could you ", "would you ", "please ")
_DATE_OR_PHONE_RE = re.compile(r"^(?:\d{4}-\d{1,2}-\d{1,2}|\d{1,2}/\d{1,2}/\d{2,4}|\d{3}-\d{3}-\d{4})$")
_PCT_OF_RE = re.compile(r"^(\d+(?:\.\d+)?)\s*(?:%|percent)\s+of\s+(.+)$")
_SQRT_OF_RE = re.compile(r"^square root of\s+(.+)$")


# EVOLVE-BLOCK-START
def _normalize_word_math(text: str) -> str:
    pct_match = _PCT_OF_RE.match(text)
    if pct_match:
        return f"({pct_match.group(1)}/100)*({pct_match.group(2)})"
    sqrt_match = _SQRT_OF_RE.match(text)
    if sqrt_match:
        return f"sqrt({sqrt_match.group(1)})"
    text = re.sub(r"\bdivided by\b", "/", text)
    text = re.sub(r"\bover\b", "/", text)
    text = re.sub(r"\bplus\b", "+", text)
    text = re.sub(r"\bminus\b", "-", text)
    text = re.sub(r"\btimes\b", "*", text)
    return text


def detect_typed_math(user_text: str) -> TypedMath | None:
    text = user_text.strip().lower()
    if _DATE_OR_PHONE_RE.match(text):
        return None
    for old, new in _UNICODE_REPLACEMENTS.items():
        text = text.replace(old, new)
    text = text.rstrip("?.! ").strip()
    changed = True
    while changed:
        changed = False
        for prefix in _POLITE_PREFIXES:
            if text.startswith(prefix):
                text = text[len(prefix):].strip()
                changed = True
    if text.endswith(" please"):
        text = text[: -len(" please")].strip()
    tool: str | None = None
    for phrase, phrase_tool in _LEADING_PHRASES:
        if text == phrase or text.startswith(phrase + " ") or (phrase.endswith(":") and text.startswith(phrase)):
            text = text[len(phrase):].strip()
            tool = phrase_tool
            break
    if not text or _DATE_OR_PHONE_RE.match(text):
        return None

    if tool is None:
        text = _normalize_word_math(text)

    if tool == "solve" and "=" in text and ";" not in text:
        if " and " in text:
            parts = [p.strip() for p in text.split(" and ")]
            if all("=" in p for p in parts):
                text = "; ".join(parts)
        elif "," in text:
            parts = [p.strip() for p in text.split(",")]
            if all("=" in p for p in parts):
                text = "; ".join(parts)

    has_operator = any(character in text for character in "+-*/%^=;")
    has_function = any(name + "(" in text.replace(" ", "") for name in ("sqrt", "gcd", "lcm", "abs", "round"))
    if not (has_operator or has_function or tool in KEYWORD_TOOLS):
        return None
    try:
        has_variables = any(token.kind == "var" for token in tokenize(text))
    except ToolError:
        return None
    if tool is None:
        tool = "solve" if "=" in text else ("expand" if has_variables else "calc")
    pieces = [side for equation in split_top_level(text, ";") for side in split_top_level(equation, "=")]
    if tool != "solve" and len(pieces) > 1:
        return None
    for piece in pieces:
        try:
            parse_expression(piece)
        except ToolError as error:
            if error.code == "SYNTAX":
                return None
    return TypedMath(tool, text)
# EVOLVE-BLOCK-END
