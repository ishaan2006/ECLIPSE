"""Decode constraint for v1 tool calls written between ``<calc>`` and ``</calc>``.

Extends the E048 operand rule (``reference/stage3_calc_constraint.py``) to the four v1 tools. The rule is written
over characters, so it works for any ``tok_v1`` segmentation: a token is allowed when the span text so far plus the
token's text (``▁`` read as a space) is still a prefix of some valid span. ``</calc>`` is allowed when the text is
a complete valid span.

A valid span (strict model grammar; the tool parser itself accepts more, e.g. implicit multiplication):

* optional single leading space, then either a calc expression, or a keyword ``solve``, ``expand`` or ``factor``
  followed by exactly one space and an expression; no other spaces;
* expressions use numbers, ``+ - * / % ^ ( )``, functions ``sqrt abs gcd lcm round`` with ``(`` and ``,``, the
  constant ``pi``, and the variables ``x y z`` (not in calc); multiplication is always written with ``*``;
* ``solve`` may use ``=`` once per equation and ``;`` between up to 3 equations, each of which then needs ``=``;
* at most one unary minus in a row, bracket depth at most 4, function arity checked;
* every number literal must be a number from the context (prompt, earlier replies, injected results) or from
  ``TOOL_CONSTANT_NUMBERS``.

Small integers 0 to 10 are constants here because algebra needs them ("doubled" is ``2*x``, "squared" is ``^2``).
That reopens part of the copy problem E048 closed (a typed ``32`` can be cut to the constant ``3``). Two things
handle it, both merged from experiment S3-TC01: unit constants (12, 60, 24, 365, 5280, 1000, 100, 16, 36, 168, 3600)
are allowed only when the context has a word that asks for them (``allowed_numbers_for_context``), and
``ToolSpanConstraint.select_token`` prefers extending a typed number over stopping at a shorter constant.

The extension bonus (``EXTENSION_BONUS``) was tuned against simulated logits, not the trained model. Retune it on
real logits before relying on it.
"""
from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable, Sequence
from pathlib import Path

from reference.stage3_calc_constraint import CALC_CLOSE_TOKEN_ID, UNIT_CONSTANT_NUMBERS
from reference.stage3_tool_math import (
    FUNCTION_ARITY,
    MAXIMUM_FRACTION_DIGITS,
    MAXIMUM_INTEGER_DIGITS,
    UNSUPPORTED_FUNCTIONS,
)
from reference.stage3_tools import CALL_KEYWORDS, UNIT_NAMES

KEYWORDS = tuple(CALL_KEYWORDS.values())  # solve, expand, fac, int, conv, at
# Functions the model may write. sin, log and the others are refused by the tool ("no trig"), so a call is allowed and
# the injected tag tells the model why it cannot answer.
SPAN_FUNCTION_ARITY = {**FUNCTION_ARITY, **{name: (1, 1) for name in UNSUPPORTED_FUNCTIONS}}
MAXIMUM_ASSIGNMENTS = 3
TOOL_VARIABLES = ("x", "y", "z")
TOOL_CONSTANT_NUMBERS = tuple(dict.fromkeys((*UNIT_CONSTANT_NUMBERS, *(str(n) for n in range(11)), "0.5")))
_UNIT_NAME_SYNONYMS: dict[str, str] = {
    "inch": "in", "inches": "in",
    "foot": "ft", "feet": "ft",
    "yard": "yd", "yards": "yd",
    "mile": "mi", "miles": "mi",
    "meter": "m", "meters": "m", "metre": "m", "metres": "m",
    "centimeter": "cm", "centimeters": "cm", "centimetre": "cm", "centimetres": "cm",
    "millimeter": "mm", "millimeters": "mm", "millimetre": "mm", "millimetres": "mm",
    "kilometer": "km", "kilometers": "km", "kilometre": "km", "kilometres": "km",
    "second": "s", "seconds": "s", "sec": "s", "secs": "s",
    "minute": "min", "minutes": "min", "mins": "min",
    "hour": "hr", "hours": "hr", "hrs": "hr",
    "day": "day", "days": "day",
    "week": "wk", "weeks": "wk",
    "year": "yr", "years": "yr",
    "gram": "g", "grams": "g",
    "kilogram": "kg", "kilograms": "kg", "kilo": "kg", "kilos": "kg",
    "milligram": "mg", "milligrams": "mg",
    "ounce": "oz", "ounces": "oz",
    "pound": "lb", "pounds": "lb", "lbs": "lb",
    "liter": "l", "liters": "l", "litre": "l", "litres": "l",
    "milliliter": "ml", "milliliters": "ml",
    "cup": "cup", "cups": "cup",
    "quart": "qt", "quarts": "qt",
    "gallon": "gal", "gallons": "gal",
    "celsius": "c", "centigrade": "c",
    "fahrenheit": "f",
    "kelvin": "k",
}
VALID_UNITS: frozenset[str] = frozenset(UNIT_NAMES)
EXTENSION_BONUS = 6.0  # added to a digit token that extends the typed number toward a longer context number
# Unit constants and the context words that unlock them. Each entry is (constant, groups): the constant is allowed when
# the context has at least one word from every group. Constants not listed here (0 to 10, 0.5, 3, 7, 2) are always allowed.
_UNIT_TRIGGERS: tuple[tuple[str, tuple[frozenset[str], ...]], ...] = (
    ("12", (frozenset({"inch", "inches", "foot", "feet", "ft", "dozen", "month", "months"}),)),
    ("60", (frozenset({"second", "seconds", "sec", "minute", "minutes", "min"}),)),
    ("24", (frozenset({"hour", "hours", "hr"}), frozenset({"day", "days"}))),
    ("365", (frozenset({"day", "days"}), frozenset({"year", "years"}))),
    ("5280", (frozenset({"mile", "miles", "mi"}),)),
    ("1000", (frozenset({"kilometer", "kilometers", "km", "kilogram", "kilograms", "kg", "ml", "milliliter", "milliliters",
                         "thousand"}),)),
    ("100", (frozenset({"centimeter", "centimeters", "cm", "percent", "percentage", "%", "cent", "cents", "hundred"}),)),
    ("16", (frozenset({"ounce", "ounces", "oz", "pound", "pounds", "lb", "lbs"}),)),
    ("36", (frozenset({"yard", "yards", "yd"}),)),
    ("168", (frozenset({"hour", "hours", "hr"}), frozenset({"week", "weeks"}))),
    ("3600", (frozenset({"second", "seconds", "sec"}), frozenset({"hour", "hours", "hr"}))),
)
GATED_UNIT_CONSTANTS = frozenset(constant for constant, _ in _UNIT_TRIGGERS)
MAXIMUM_SPAN_BRACKET_DEPTH = 4
MAXIMUM_SPAN_EQUATIONS = 3
FIRST_ORDINARY_TOKEN_ID = 10  # IDs 0..9 are control and special tokens in tok_v1
SPAN_CHARACTERS = frozenset("0123456789abcdefghijklmnopqrstuvwxyz+-*/%^().,=; ")
_NUMBER_PATTERN = re.compile(r"\d+(?:\.\d+)?")
_USED_OPERAND_PATTERN = re.compile(r"(?<!\^)\b\d+(?:\.\d+)?\b")


def collect_context_number_literals(context_text: str) -> list[str]:
    """Every number literal in the context: whole decimals (``1.75``) and every digit run (``1``, ``75``)."""
    literals: list[str] = []
    for match in _NUMBER_PATTERN.finditer(context_text):
        literals.append(match.group())
        literals.extend(re.findall(r"\d+", match.group()))
    return [
        literal for literal in dict.fromkeys(literals)
        if len(literal.partition(".")[0]) <= MAXIMUM_INTEGER_DIGITS
        and len(literal.partition(".")[2]) <= MAXIMUM_FRACTION_DIGITS
    ]


def triggered_unit_constants(context_text: str) -> list[str]:
    """Gated unit constants that the context asks for (``96 inches to feet`` unlocks 12)."""
    words = set(re.findall(r"[a-z%]+", context_text.lower()))
    return [constant for constant, groups in _UNIT_TRIGGERS if all(words & group for group in groups)]


def allowed_numbers_for_context(context_text: str) -> tuple[str, ...]:
    """Number literals a span may use: numbers in the context, the always-allowed constants, and triggered unit constants."""
    always = [n for n in TOOL_CONSTANT_NUMBERS if n not in GATED_UNIT_CONSTANTS]
    return tuple(dict.fromkeys((*collect_context_number_literals(context_text), *always, *triggered_unit_constants(context_text))))


class ToolSpanGrammar:
    """Character-level state of one tool span. ``feed`` returns False (and must not be used again) on a violation.

    Spans: ``EXPR`` (calc), ``solve EQ[;EQ...]``, ``expand EXPR``, ``fac EXPR``, ``int EXPR[,A,B]``,
    ``conv NUMBER UNIT UNIT`` and ``at EXPR,x=V[,y=V...]``. Products may be implicit (``2x``, ``(x+1)(x-2)``,
    ``x(x+3)``, ``xy``). ``ans`` (the previous result) is allowed when ``ans_available``.
    """

    def __init__(self, allowed_numbers: Iterable[str], ans_available: bool = False) -> None:
        self.allowed_numbers = frozenset(allowed_numbers)
        self.ans_available = ans_available
        self.phase = "start"        # "start": leading space and keyword letters; "expr" or "conv" after the keyword
        self.head = ""              # letters seen in the start phase
        self.leading_space = False
        self.tool = "calc"          # calc or one of KEYWORDS
        self.expect_operand = True
        self.last_unary = False
        self.last_end: str | None = None  # what ended the last operand: "num", "var", "const" or "close"
        self.literal: str | None = None
        self.identifier: str | None = None
        self.pending_function: str | None = None
        self.frames: list[list] = []  # ["p"] or ["f", name, commas_seen]
        self.equations = 1
        self.has_equals = False
        self.bound_commas = 0       # int: commas separating the integrand from its two bounds
        self.assign: str | None = None  # at: None in the expression, then "var", "eq", "value" for each x=V
        self.assignments = 0
        self.conv_text = ""         # conv: text after the keyword

    def copy(self) -> ToolSpanGrammar:
        clone = ToolSpanGrammar.__new__(ToolSpanGrammar)
        clone.__dict__.update(self.__dict__)
        clone.frames = [list(frame) for frame in self.frames]
        return clone

    # ---- helpers ---------------------------------------------------------------------------------------------

    def _names(self) -> tuple[str, ...]:
        return (*SPAN_FUNCTION_ARITY, "pi", *(("ans",) if self.ans_available else ()))

    def _identifiers(self) -> tuple[str, ...]:
        numeric_only = (self.tool == "calc" or (self.tool == "int" and self.bound_commas > 0)
                        or (self.tool == "at" and self.assign == "value"))
        return self._names() if numeric_only else (*self._names(), *TOOL_VARIABLES)

    def _literal_prefix_ok(self, literal: str) -> bool:
        return any(number.startswith(literal) for number in self.allowed_numbers)

    def _end_literal(self) -> bool:
        if self.literal not in self.allowed_numbers:
            return False
        self.literal = None
        self.expect_operand = False
        self.last_end = "num"
        return True

    def _end_identifier(self) -> bool:
        name = self.identifier
        self.identifier = None
        if name not in self._identifiers():
            return False
        if name in SPAN_FUNCTION_ARITY:
            self.pending_function = name
        else:
            self.expect_operand = False
            self.last_end = "var" if name in TOOL_VARIABLES else "const"
        return True

    def _enter(self, tool: str) -> None:
        self.tool = tool
        self.phase = "conv" if tool == "conv" else "expr"
        self.expect_operand = True

    # ---- feeding ---------------------------------------------------------------------------------------------

    def feed(self, character: str) -> bool:
        if self.phase == "start":
            return self._feed_start(character)
        if self.phase == "conv":
            return self._feed_conv(character)
        return self._feed_expression(character)

    def feed_text(self, text: str) -> bool:
        return all(self.feed(character) for character in text)

    def _feed_start(self, character: str) -> bool:
        if character == " " and not self.head and not self.leading_space:
            self.leading_space = True
            return True
        if character.isalpha() and character in SPAN_CHARACTERS:
            candidate = self.head + character
            if any(name.startswith(candidate) for name in (*KEYWORDS, *self._names())):
                self.head = candidate
                return True
            return False
        if character == " " and self.head in KEYWORDS:
            self._enter(self.head)
            self.head = ""
            return True
        # not a keyword: the start-phase letters (if any) begin a calc expression
        head, self.head = self.head, ""
        self._enter("calc")
        return self.feed_text(head) and self._feed_expression(character)

    # conv NUMBER UNIT UNIT --------------------------------------------------------------------------------------

    def _conv_value_ok(self, value: str, complete: bool) -> bool:
        if self.ans_available and ("ans" == value or (not complete and "ans".startswith(value) and value)):
            return True
        digits = value.removeprefix("-")
        if not digits:
            return not complete
        if complete:
            return digits in self.allowed_numbers
        return self._literal_prefix_ok(digits)

    def _conv_ok(self, text: str, complete: bool) -> bool:
        parts = text.split(" ")
        if len(parts) > 3 or (complete and len(parts) != 3):
            return False
        for index, part in enumerate(parts):
            last = index == len(parts) - 1 and not complete
            if index == 0:
                if not self._conv_value_ok(part, complete=not last):
                    return False
            elif last:
                if not any(unit.startswith(part) for unit in UNIT_NAMES):
                    return False
            elif part not in UNIT_NAMES:
                return False
        return True

    def _feed_conv(self, character: str) -> bool:
        if character not in SPAN_CHARACTERS:
            return False
        text = self.conv_text + character
        if not self._conv_ok(text, complete=False):
            return False
        self.conv_text = text
        value = text.lstrip("-")
        self.literal = value if " " not in text and value[:1].isdigit() else None
        return True

    # expressions ------------------------------------------------------------------------------------------------

    def _feed_expression(self, character: str) -> bool:
        if self.tool == "at" and self.assign in ("var", "eq"):
            if self.assign == "var":
                if character in TOOL_VARIABLES:
                    self.assign = "eq"
                    return True
                return False
            if character == "=":
                self.assign = "value"
                self.expect_operand = True
                self.last_unary = False
                return True
            return False
        if self.literal is not None:
            if character.isdigit() or character == ".":
                candidate = self.literal + character
                if not self._literal_prefix_ok(candidate):
                    return False
                self.literal = candidate
                return True
            if not self._end_literal():
                return False
        if self.identifier is not None:
            if character.isalpha():
                candidate = self.identifier + character
                if any(name.startswith(candidate) for name in self._identifiers()):
                    self.identifier = candidate
                    return True
                if self.identifier in TOOL_VARIABLES and character in TOOL_VARIABLES and character in self._identifiers():
                    self.identifier = character  # implicit product of variables: xy
                    self.last_end = "var"
                    return True
                return False
            if not self._end_identifier():
                return False
        if self.pending_function is not None:
            if character != "(" or len(self.frames) >= MAXIMUM_SPAN_BRACKET_DEPTH:
                return False
            self.frames.append(["f", self.pending_function, 0])
            self.pending_function = None
            self.expect_operand = True
            return True
        if self.expect_operand:
            if character.isdigit():
                if not self._literal_prefix_ok(character):
                    return False
                self.literal, self.last_unary = character, False
                return True
            if character.isalpha():
                if not any(name.startswith(character) for name in self._identifiers()):
                    return False
                self.identifier, self.last_unary = character, False
                return True
            if character == "(":
                if len(self.frames) >= MAXIMUM_SPAN_BRACKET_DEPTH:
                    return False
                self.frames.append(["p"])
                self.last_unary = False
                return True
            if character == "-" and not self.last_unary:
                self.last_unary = True
                return True
            return False
        # an operand is complete
        if character in "+-*/%^":
            self.expect_operand = True
            return True
        if character == "(" or character.isalpha():  # implicit product: 2x, 2(x+1), (x+1)(x-2), x(x+3), 2pi
            if self.last_end in ("num", "close") or (character == "(" and self.last_end in ("var", "const")):
                self.expect_operand = True
                self.last_unary = False
                return self._feed_expression(character)
            return False
        if character == ")":
            if not self.frames:
                return False
            frame = self.frames[-1]
            if frame[0] == "f" and frame[2] + 1 < SPAN_FUNCTION_ARITY[frame[1]][0]:
                return False
            self.frames.pop()
            self.last_end = "close"
            return True
        if character == ",":
            if not self.frames:
                if self.tool == "int" and self.bound_commas < 2:
                    self.bound_commas += 1
                    self.expect_operand = True
                    return True
                if self.tool == "at" and self.assignments < MAXIMUM_ASSIGNMENTS:
                    self.assign = "var"
                    self.assignments += 1
                    return True
                return False
            frame = self.frames[-1]
            if frame[0] != "f" or frame[2] + 1 >= SPAN_FUNCTION_ARITY[frame[1]][1]:
                return False
            frame[2] += 1
            self.expect_operand = True
            return True
        if character == "=":
            if self.tool != "solve" or self.frames or self.has_equals:
                return False
            self.has_equals = True
            self.expect_operand = True
            return True
        if character == ";":
            if (self.tool != "solve" or self.frames or not self.has_equals
                    or self.equations >= MAXIMUM_SPAN_EQUATIONS):
                return False
            self.equations += 1
            self.has_equals = False
            self.expect_operand = True
            return True
        return False

    def is_complete(self) -> bool:
        """True when the text fed so far is a whole valid span (``</calc>`` may follow)."""
        state = self.copy()
        if state.phase == "conv":
            return state._conv_ok(state.conv_text, complete=True)
        if state.phase == "start":
            if not state.head:
                return False
            head, state.head = state.head, ""
            state._enter("calc")
            if not state.feed_text(head):
                return False
        if state.literal is not None and not state._end_literal():
            return False
        if state.identifier is not None and not state._end_identifier():
            return False
        if state.pending_function is not None or state.expect_operand or state.frames:
            return False
        if state.tool == "int" and state.bound_commas == 1:
            return False  # needs both bounds
        if state.tool == "at":
            return state.assign == "value"
        return not (state.tool == "solve" and state.equations > 1 and not state.has_equals)


def span_text_is_accepted(text: str, allowed_numbers: Iterable[str], ans_available: bool = False) -> bool:
    grammar = ToolSpanGrammar(allowed_numbers, ans_available)
    return grammar.feed_text(text) and grammar.is_complete()


def piece_text(piece: str) -> str:
    return piece.replace("▁", " ")


def load_tok_v1_pieces(vocab_path: str | Path) -> list[str]:
    """Pieces of a SentencePiece ``.vocab`` file, index = token ID."""
    lines = Path(vocab_path).read_text(encoding="utf-8").splitlines()
    return [line.split("\t", 1)[0] for line in lines]


_TRIE_TABLES_CACHE: dict[tuple[int, int], dict] = {}


def _get_trie_tables(pieces: Sequence[str]) -> dict:
    key = (id(pieces), len(pieces))
    cached = _TRIE_TABLES_CACHE.get(key)
    if cached is not None and cached["pieces"] is pieces:
        return cached
    texts: dict[int, str] = {}
    root: list = [{}, []]  # [children dict char -> node, token ids ending here]
    for token_id in range(FIRST_ORDINARY_TOKEN_ID, len(pieces)):
        text = piece_text(pieces[token_id])
        if text and set(text) <= SPAN_CHARACTERS:
            texts[token_id] = text
            node = root
            for character in text:
                child = node[0].get(character)
                if child is None:
                    child = [{}, []]
                    node[0][character] = child
                node = child
            node[1].append(token_id)
    candidates = tuple(sorted([CALC_CLOSE_TOKEN_ID, *texts.keys()]))
    table = {
        "pieces": pieces,
        "texts": texts,
        "root": root,
        "candidates": candidates,
        "candidate_set": frozenset(candidates),
        "allowed_cache": {},
    }
    _TRIE_TABLES_CACHE[key] = table
    return table


def _grammar_state_key(grammar: ToolSpanGrammar) -> tuple:
    return (
        grammar.allowed_numbers, grammar.ans_available,
        grammar.phase, grammar.head, grammar.leading_space, grammar.tool,
        grammar.expect_operand, grammar.last_unary, grammar.last_end,
        grammar.literal, grammar.identifier, grammar.pending_function,
        tuple(tuple(frame) for frame in grammar.frames),
        grammar.equations, grammar.has_equals, grammar.bound_commas,
        grammar.assign, grammar.assignments, grammar.conv_text,
    )


class ToolSpanConstraint:
    """Token-level wrapper over ``ToolSpanGrammar`` for one ``<calc>`` span.

    ``context_text`` is the decoded context before the span (prompt, earlier turns, injected results).
    Candidates are ``</calc>`` plus every ordinary token whose text uses only span characters, in ascending ID
    order (the runtime breaks logit ties toward the lowest ID).
    """

    def __init__(self, context_text: str, pieces: Sequence[str], ans_available: bool | None = None) -> None:
        self.context_text = context_text
        if ans_available is None:
            ans_available = "</calc>" in context_text  # an earlier call in the conversation left a result
        self._numbers = allowed_numbers_for_context(context_text)
        self._numbers_key = frozenset(self._numbers)
        self.grammar = ToolSpanGrammar(self._numbers, ans_available)
        self.pieces = pieces
        self.text = ""
        self._tables = _get_trie_tables(pieces)
        self.candidate_token_ids = self._tables["candidates"]
        self._candidate_set = self._tables["candidate_set"]

    def token_is_allowed(self, token_id: int) -> bool:
        token_id = int(token_id)
        if token_id == CALC_CLOSE_TOKEN_ID:
            return self.grammar.is_complete()
        if token_id not in self._candidate_set:
            return False
        trial = self.grammar.copy()
        return trial.feed_text(self._tables["texts"][token_id])

    def _compute_allowed(self) -> list[int]:
        allowed: list[int] = []
        if self.grammar.is_complete():
            allowed.append(CALC_CLOSE_TOKEN_ID)
        stack = [(self._tables["root"], self.grammar)]
        while stack:
            node, grammar = stack.pop()
            for character, child in node[0].items():
                trial = grammar.copy()
                if not trial.feed(character):
                    continue
                if child[1]:
                    allowed.extend(child[1])
                if child[0]:
                    stack.append((child, trial))
        return sorted(set(allowed))

    def allowed_token_ids(self) -> list[int]:
        key = (self._numbers_key, _grammar_state_key(self.grammar))
        cache = self._tables["allowed_cache"]
        cached = cache.get(key)
        if cached is None:
            cached = cache[key] = self._compute_allowed()
        return list(cached)

    def advance(self, token_id: int) -> None:
        token_id = int(token_id)
        if not self.token_is_allowed(token_id):
            raise ValueError(f"token {token_id} is not allowed after {self.text!r}")
        if token_id == CALC_CLOSE_TOKEN_ID:
            return
        text = self._tables["texts"][token_id]
        if not self.grammar.feed_text(text):
            raise AssertionError("allowed token failed to feed")
        self.text += text

    def select_token(self, logits: Sequence[float]) -> int:
        """Pick the next allowed token for ``logits`` (higher is better, ties go to the lowest ID).

        Plain argmax over the allowed tokens, except while a number is being typed: if the digits so far are a valid
        constant or context number but are also the start of a longer context or unit number that is still unused
        (``3`` while ``32`` is in the prompt), digit tokens that extend toward it get ``EXTENSION_BONUS``. That stops
        ``8*32`` from being cut short to ``8*3``. Merged from experiment S3-TC01 (iteration 5): a number after ``^``
        is never extended, and numbers already used in the span are not counted as available.
        """
        allowed = self.allowed_token_ids()
        if not allowed:
            raise ValueError("no allowed tokens")
        literal = self.grammar.literal
        if literal is not None and not self.text.endswith("^" + literal):
            operand_text = self.text
            if self.grammar.tool != "calc":
                operand_text = operand_text[: -len(literal)]  # the literal being typed is not yet used
            unused = Counter(_NUMBER_PATTERN.findall(self.context_text)) - Counter(_USED_OPERAND_PATTERN.findall(operand_text))
            unit_numbers = triggered_unit_constants(self.context_text)
            targets = [n for n in set(unused) | set(unit_numbers) if len(n) > len(literal) and n.startswith(literal)]
            if targets and literal not in unused and literal not in unit_numbers:
                scale = 85.0 if hasattr(logits, "dtype") and str(logits.dtype).startswith(("int", "uint")) else 1.0
                bonus = EXTENSION_BONUS * scale
                def score(token_id: int) -> tuple[float, int]:
                    text = piece_text(self.pieces[token_id])
                    extends = (token_id != CALC_CLOSE_TOKEN_ID and all(c.isdigit() or c == "." for c in text)
                               and any(n.startswith(literal + text) for n in targets))
                    return (float(logits[token_id]) + (bonus if extends else 0.0), -token_id)
                return max(allowed, key=score)
        if "<user>" in self.context_text and self.grammar.phase == "conv":
            parts = self.grammar.conv_text.split()
            # Target unit slot: either right after from-unit with space, or typing the target unit
            # E.g. parts = ['38', 'yd'] (with or without trailing space), or parts = ['38', 'yd', 'f']
            if len(parts) >= 2:
                prefix = parts[2] if len(parts) >= 3 else ""
                last_user = self.context_text.rsplit("<user>", 1)[-1].lower()
                user_words = re.findall(r"[a-z]+", last_user)
                target_units: set[str] = set()
                for w in user_words:
                    if w in _UNIT_NAME_SYNONYMS:
                        target_units.add(_UNIT_NAME_SYNONYMS[w])
                    elif w in VALID_UNITS and len(w) >= 2 and w not in {"in", "s", "m", "g", "l", "c", "f", "k"}:
                        target_units.add(w)
                from_unit = parts[1]
                target_units.discard(from_unit)
                if target_units:
                    scale = 85.0 if hasattr(logits, "dtype") and str(logits.dtype).startswith(("int", "uint")) else 1.0
                    bonus = EXTENSION_BONUS * scale
                    def conv_score(token_id: int) -> tuple[float, int]:
                        text = piece_text(self.pieces[token_id]).strip()
                        # Prefer tokens that extend prefix toward target_units, or ' ' if trailing space needed
                        matches = bool(text) and any(u.startswith(prefix + text) for u in target_units)
                        return (float(logits[token_id]) + (bonus if matches else 0.0), -token_id)
                    return max(allowed, key=conv_score)
        return max(allowed, key=lambda token_id: (float(logits[token_id]), -token_id))
