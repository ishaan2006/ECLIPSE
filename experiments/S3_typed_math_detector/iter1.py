"""Iteration 1: reject ISO dates, polite prefixes, solve-system separators, and leading phrases."""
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
    ("solve", "solve"), ("find x:", "solve"), ("find x", "solve"),
    ("multiply out", "expand"), ("expand", "expand"), ("simplify", None),
    ("factor completely:", "factor"), ("factor completely", "factor"),
    ("factorise", "factor"), ("factorize", "factor"), ("factor", "factor"),
    ("what is the", None), ("what is", None), ("what's", None), ("whats", None),
    ("calculate", None), ("compute", None), ("evaluate", None), ("work out", None),
)
_UNICODE_REPLACEMENTS = {"×": "*", "÷": "/", "−": "-", "²": "^2", "³": "^3", "√": "sqrt"}
_POLITE_PREFIXES = ("can you ", "could you ", "would you ", "please ")
_ISO_DATE_RE = re.compile(r"^\d{4}-\d{1,2}-\d{1,2}$")


# EVOLVE-BLOCK-START
def detect_typed_math(user_text: str) -> TypedMath | None:
    text = user_text.strip().lower()
    if _ISO_DATE_RE.match(text):
        return None
    for old, new in _UNICODE_REPLACEMENTS.items():
        text = text.replace(old, new)
    text = text.rstrip("?.! ").strip()
    for prefix in _POLITE_PREFIXES:
        if text.startswith(prefix):
            text = text[len(prefix):].strip()
    if text.endswith(" please"):
        text = text[: -len(" please")].strip()
    tool: str | None = None
    for phrase, phrase_tool in _LEADING_PHRASES:
        if text == phrase or text.startswith(phrase + " ") or (phrase.endswith(":") and text.startswith(phrase)):
            text = text[len(phrase):].strip()
            tool = phrase_tool
            break
    if not text or _ISO_DATE_RE.match(text):
        return None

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
