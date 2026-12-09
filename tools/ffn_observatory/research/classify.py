"""Auto failure classifier (O2 / R02): syntax first, then operator/direction, copy-plus-structure, copy-only, unknown.

Syntax validity is decided by reference/stage3_calc_evaluator.py (the same grammar the runtime uses). A separate
recursive-descent parser builds the tree used for structure comparison; the fuzz test checks that the two agree.

Labels are multi-label evidence. ``primary`` is one deterministic category chosen in this order:
1. syntax: the produced text does not parse (including the runtime's ERR).
2. operator/direction: the multiset of operators differs, or, with the same operator sequence, a non-commutative
   operator has its operands swapped (full swap, or a moved operand).
3. copy-plus-structure: same operators but a different arrangement or grouping, with no operator substitution.
4. copy-only: identical structure with different numeric literals.
5. unknown: values differ and no rule above applies. Never forced into another category.
Rows whose gold cannot be evaluated are "unscored". Equal numeric values are "none" (not a failure).
Versioned by CLASSIFIER_VERSION; audited manual overrides are kept apart in separate records with author, reason,
and time, and never overwrite the underlying machine classification.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field

from reference.stage3_calc_evaluator import CalcRangeError, CalcSyntaxError, evaluate_expression

CLASSIFIER_VERSION = "failure-classes-v1"
PRIMARY_SYNTAX = "syntax"
PRIMARY_OPERATOR_DIRECTION = "operator_direction"
PRIMARY_COPY_PLUS_STRUCTURE = "copy_plus_structure"
PRIMARY_COPY_ONLY = "copy_only"
PRIMARY_UNKNOWN = "unknown"
PRIMARY_NONE = "none"
PRIMARY_UNSCORED = "unscored"
VALID_PRIMARY_CATEGORIES = frozenset({
    PRIMARY_SYNTAX,
    PRIMARY_OPERATOR_DIRECTION,
    PRIMARY_COPY_PLUS_STRUCTURE,
    PRIMARY_COPY_ONLY,
    PRIMARY_UNKNOWN,
    PRIMARY_NONE,
    PRIMARY_UNSCORED,
})
COMMUTATIVE_OPERATORS = frozenset({"+", "*"})
_TOKEN_PATTERN = re.compile(r"\s*(?:(\d+)|(.))")
_OPERATOR_SYMBOLS = "+-*/%()"


class _Syntax(Exception):
    pass


def _tokenize(expression: str) -> list[str]:
    tokens: list[str] = []
    offset = 0
    while offset < len(expression):
        match = _TOKEN_PATTERN.match(expression, offset)
        if match is None:
            if expression[offset:].isspace():
                break
            raise _Syntax(f"invalid character at offset {offset}")
        digits, symbol = match.groups()
        if digits is None and symbol not in _OPERATOR_SYMBOLS:
            raise _Syntax(f"unsupported character {symbol!r}")
        tokens.append(digits if digits is not None else symbol)
        offset = match.end()
    return tokens


class _TreeParser:
    """Mirror of the evaluator's grammar. Nodes: ("num", int), ("neg", node), ("bin", op, left, right)."""

    def __init__(self, tokens: list[str]) -> None:
        self.tokens = tokens
        self.index = 0

    def _peek(self) -> str | None:
        return self.tokens[self.index] if self.index < len(self.tokens) else None

    def _take(self) -> str:
        token = self._peek()
        if token is None:
            raise _Syntax("unexpected end of expression")
        self.index += 1
        return token

    def parse(self):
        node = self._sum()
        if self._peek() is not None:
            raise _Syntax(f"unexpected token {self._peek()!r}")
        return node

    def _sum(self):
        node = self._product()
        while self._peek() in ("+", "-"):
            operator = self._take()
            node = ("bin", operator, node, self._product())
        return node

    def _product(self):
        node = self._unary()
        while self._peek() in ("*", "/", "%"):
            operator = self._take()
            node = ("bin", operator, node, self._unary())
        return node

    def _unary(self):
        if self._peek() == "+":
            self._take()
            return self._unary()
        if self._peek() == "-":
            self._take()
            next_token = self._peek()
            if next_token is not None and next_token.isdigit():
                self._take()
                return ("num", -int(next_token, 10))
            return ("neg", self._unary())
        if self._peek() == "(":
            self._take()
            node = self._sum()
            if self._take() != ")":
                raise _Syntax("expected closing parenthesis")
            return node
        token = self._take()
        if not token.isdigit():
            raise _Syntax(f"expected integer, got {token!r}")
        return ("num", int(token, 10))


def parse_expression_tree(expression: str):
    """Return the tree, or None when the text is not in the grammar. Range is not checked here."""
    if not isinstance(expression, str) or not expression:
        return None
    try:
        return _TreeParser(_tokenize(expression)).parse()
    except _Syntax:
        return None


def _canonical(node) -> str:
    if node[0] == "num":
        return f"{node[1]}"
    if node[0] == "neg":
        return f"(neg {_canonical(node[1])})"
    return f"({node[1]} {_canonical(node[2])} {_canonical(node[3])})"


def _structure(node) -> str:
    if node[0] == "num":
        return "N"
    if node[0] == "neg":
        return f"(neg {_structure(node[1])})"
    return f"({node[1]} {_structure(node[2])} {_structure(node[3])})"


def _preorder(node, out: list) -> list:
    if node[0] == "num":
        out.append(("num", node[1]))
    elif node[0] == "neg":
        out.append(("op", "neg"))
        _preorder(node[1], out)
    else:
        out.append(("op", node[1]))
        _preorder(node[2], out)
        _preorder(node[3], out)
    return out


def _operators(node) -> Counter:
    return Counter(item[1] for item in _preorder(node, []) if item[0] == "op")


def _literals(node) -> list[int]:
    return [item[1] for item in _preorder(node, []) if item[0] == "num"]


def _binary_nodes(node, out: list) -> list:
    if node[0] == "bin":
        out.append(node)
        _binary_nodes(node[2], out)
        _binary_nodes(node[3], out)
    elif node[0] == "neg":
        _binary_nodes(node[1], out)
    return out


def _direction_reversal(gold_tree, produced_tree) -> bool:
    """Same operator sequence, and a non-commutative node whose operands moved (fully swapped or partly moved)."""
    gold_nodes = _binary_nodes(gold_tree, [])
    produced_nodes = _binary_nodes(produced_tree, [])
    if [node[1] for node in gold_nodes] != [node[1] for node in produced_nodes]:
        return False
    for gold_node, produced_node in zip(gold_nodes, produced_nodes, strict=True):
        operator = gold_node[1]
        if operator in COMMUTATIVE_OPERATORS:
            continue
        gold_left, gold_right = _canonical(gold_node[2]), _canonical(gold_node[3])
        produced_left, produced_right = _canonical(produced_node[2]), _canonical(produced_node[3])
        if gold_left == gold_right:
            continue
        full_swap = produced_left == gold_right and produced_right == gold_left
        moved_right_to_left = produced_left == gold_right and produced_left != gold_left
        if full_swap or moved_right_to_left:
            return True
    return False


@dataclass(frozen=True)
class ManualOverride:
    author: str
    reason: str
    time: str
    primary: str
    labels: tuple[str, ...] = ()
    evidence: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.author, str) or not self.author.strip():
            raise ValueError("override author must be a non-empty string")
        if not isinstance(self.reason, str) or not self.reason.strip():
            raise ValueError("override reason must be a non-empty string")
        if not isinstance(self.time, str) or not self.time.strip():
            raise ValueError("override time must be a non-empty string")
        if self.primary not in VALID_PRIMARY_CATEGORIES:
            raise ValueError(
                f"unknown primary category {self.primary!r}; expected one of {sorted(VALID_PRIMARY_CATEGORIES)}"
            )
        if not isinstance(self.labels, tuple):
            object.__setattr__(self, "labels", tuple(self.labels))

    @property
    def timestamp(self) -> str:
        return self.time


@dataclass(frozen=True)
class PairClassification:
    primary: str
    labels: tuple[str, ...]
    gold_scored: bool
    numerically_equal: bool | None
    gold_value: int | None
    produced_value: int | None
    classifier_version: str = CLASSIFIER_VERSION
    evidence: dict = field(default_factory=dict)
    override: ManualOverride | None = None
    machine_primary: str | None = None
    machine_labels: tuple[str, ...] | None = None

    def __post_init__(self) -> None:
        if self.machine_primary is None:
            object.__setattr__(self, "machine_primary", self.primary)
        if self.machine_labels is None:
            object.__setattr__(self, "machine_labels", self.labels)

    @property
    def has_override(self) -> bool:
        return self.override is not None

    def with_override(self, override: ManualOverride) -> PairClassification:
        """Return a new classification with audited manual override applied, preserving machine classification."""
        if not isinstance(override, ManualOverride):
            raise TypeError("override must be an instance of ManualOverride")
        orig_machine_primary = self.machine_primary if self.machine_primary is not None else self.primary
        orig_machine_labels = self.machine_labels if self.machine_labels is not None else self.labels
        eff_labels = override.labels if override.labels else orig_machine_labels
        return PairClassification(
            primary=override.primary,
            labels=eff_labels,
            gold_scored=self.gold_scored,
            numerically_equal=self.numerically_equal,
            gold_value=self.gold_value,
            produced_value=self.produced_value,
            classifier_version=self.classifier_version,
            evidence=dict(self.evidence),
            override=override,
            machine_primary=orig_machine_primary,
            machine_labels=orig_machine_labels,
        )


def apply_manual_override(
    classification: PairClassification, override: ManualOverride
) -> PairClassification:
    """Apply an audited manual override, preserving underlying machine classification."""
    return classification.with_override(override)


def _evaluate(expression: str) -> tuple[int | None, str | None]:
    """(value, error_kind). error_kind is 'syntax', 'range', or None."""
    try:
        return evaluate_expression(expression), None
    except CalcSyntaxError:
        return None, "syntax"
    except CalcRangeError:
        return None, "range"


def classify_expression_pair(
    *, gold: str | None, produced: str, override: ManualOverride | None = None
) -> PairClassification:
    """Classify one produced expression against its gold expression. See the module docstring for the order."""
    if gold is None:
        res = PairClassification(PRIMARY_UNSCORED, ("gold_missing",), False, None, None, None)
        return res.with_override(override) if override is not None else res
    gold_value, gold_error = _evaluate(gold)
    if gold_error is not None or parse_expression_tree(gold) is None:
        res = PairClassification(PRIMARY_UNSCORED, ("gold_unparsable",), False, None, None, None)
        return res.with_override(override) if override is not None else res
    gold_tree = parse_expression_tree(gold)

    produced_value, produced_error = _evaluate(produced)
    produced_tree = parse_expression_tree(produced)
    if produced_error == "syntax" or produced_tree is None:
        res = PairClassification(PRIMARY_SYNTAX, ("syntax",), True, None, gold_value, None)
        return res.with_override(override) if override is not None else res

    labels: list[str] = []
    if produced_error == "range":
        labels.append("range_error")
        res = PairClassification(PRIMARY_UNKNOWN, tuple(labels), True, False, gold_value, None)
        return res.with_override(override) if override is not None else res

    if produced_value == gold_value:
        res = PairClassification(PRIMARY_NONE, ("numerically_equal",), True, True, gold_value, produced_value)
        return res.with_override(override) if override is not None else res

    gold_operators = _operators(gold_tree)
    produced_operators = _operators(produced_tree)
    operator_substitution = gold_operators != produced_operators
    direction = (not operator_substitution) and _direction_reversal(gold_tree, produced_tree)
    structure_changed = _structure(gold_tree) != _structure(produced_tree)
    literals_changed = _literals(gold_tree) != _literals(produced_tree)

    if operator_substitution:
        labels.append("operator_substitution")
    if direction:
        labels.append("direction_reversal")
    if structure_changed and not operator_substitution:
        labels.append("placement_change")
    if literals_changed:
        labels.append("literal_change")

    if operator_substitution or direction:
        primary = PRIMARY_OPERATOR_DIRECTION
    elif structure_changed:
        primary = PRIMARY_COPY_PLUS_STRUCTURE
    elif literals_changed:
        primary = PRIMARY_COPY_ONLY
    else:
        primary = PRIMARY_UNKNOWN
    res = PairClassification(
        primary=primary,
        labels=tuple(labels),
        gold_scored=True,
        numerically_equal=False,
        gold_value=gold_value,
        produced_value=produced_value,
    )
    return res.with_override(override) if override is not None else res
