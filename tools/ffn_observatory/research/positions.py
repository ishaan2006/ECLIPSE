"""Canonical per-position labels for teacher-forced and free-generation observations."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

LABELS_VERSION = "positions-lexical-v2"
ORIGINS = ("model", "prompt", "runtime")
OPERATOR_CHARACTERS = frozenset("+-*/()")
SPACE_MARKER = "▁"
SPECIAL_PIECE_CLASSES = {"<calc>": "calc_open", "</calc>": "calc_close", "<end>": "end"}


@dataclass(frozen=True)
class PositionRecord:
    sample_id: str
    invocation: int
    input_position: int
    target_position: int
    gold_token: int | None
    predicted_token: int | None
    correct: bool | None
    gold_margin: float | None
    top_margin: float | None
    position_class: str
    class_spans: tuple[tuple[int, int, str], ...]
    origin: str
    decode_mode: str
    labels_version: str = LABELS_VERSION
    token_label: str = "output"
    role: str = "expression"
    digit_indices: tuple[int | None, ...] = ()
    causal_target_position: int | None = None
    logits_kind: str | None = None
    alignment_status: str = "teacher_forced"


def _character_class(character: str) -> str:
    if character == SPACE_MARKER or character.isspace():
        return "space"
    if character.isdigit():
        return "digit"
    if character in OPERATOR_CHARACTERS:
        return "operator"
    if character == "=":
        return "equals"
    return "other"


def piece_class_spans(piece: str, *, token_id: int, eos_id: int | None) -> tuple[tuple[int, int, str], ...]:
    if eos_id is not None and token_id == eos_id:
        return ((0, len(piece), "eos"),)
    if piece in SPECIAL_PIECE_CLASSES:
        return ((0, len(piece), SPECIAL_PIECE_CLASSES[piece]),)
    spans: list[tuple[int, int, str]] = []
    for index, character in enumerate(piece):
        kind = _character_class(character)
        if spans and spans[-1][2] == kind:
            spans[-1] = (spans[-1][0], index + 1, kind)
        else:
            spans.append((index, index + 1, kind))
    return tuple(spans) if spans else ((0, 0, "other"),)


def primary_class(spans: Sequence[tuple[int, int, str]]) -> str:
    for _, _, kind in spans:
        if kind != "space":
            return kind
    return "other"


def _digit_indices(piece: str, spans: Sequence[tuple[int, int, str]]) -> tuple[int | None, ...]:
    indices: list[int | None] = [None] * len(piece)
    digit_i = 0
    for start, end, kind in spans:
        if kind == "digit":
            for char_i in range(start, end):
                indices[char_i] = digit_i
                digit_i += 1
    return tuple(indices)


def _role(spans: Sequence[tuple[int, int, str]]) -> str:
    kinds = {kind for _, _, kind in spans}
    if "eos" in kinds:
        return "eos"
    if "operator" in kinds:
        return "operator"
    if "equals" in kinds:
        return "equals"
    if "digit" in kinds:
        return "operand"
    return "expression"


def _scores(row: np.ndarray, gold: int | None, logits_kind: str) -> tuple[int, float | None, float]:
    if row.ndim != 1 or not row.size:
        raise ValueError("each logits row must be a non-empty vocabulary vector")
    if not np.isfinite(row).all():
        raise ValueError("logits must be finite")
    predicted = int(np.argmax(row))
    ordered = np.sort(row)
    top_margin = float(ordered[-1] - ordered[-2]) if len(ordered) > 1 else None
    gold_margin = None
    if gold is not None:
        if gold < 0 or gold >= len(row):
            raise ValueError(f"gold token {gold} is outside logits vocabulary")
        if len(ordered) > 1:
            gold_margin = float(row[gold] - np.max(np.delete(row, gold)))
    return predicted, gold_margin, top_margin


def label_teacher_forced_positions(
    *, sample_id: str, token_ids: Sequence[int], origins: Sequence[str], valid_length: int,
    logits: np.ndarray | None, piece_text: Mapping[int, str], eos_id: int | None, decode_mode: str,
    gold_token_ids: Sequence[int] | None = None, invocation: int = 0,
    logits_kind: str = "raw", token_labels: Sequence[str] | None = None,
) -> list[PositionRecord]:
    """Label valid causal targets; logits row t scores token t+1. logits_kind records score provenance."""
    if logits_kind not in ("raw", "constraint_masked"):
        raise ValueError("logits_kind must be 'raw' or 'constraint_masked'")
    if len(origins) != len(token_ids):
        raise ValueError(f"origins has length {len(origins)} but token_ids has length {len(token_ids)}")
    if not 0 < valid_length <= len(token_ids):
        raise ValueError(f"valid_length {valid_length} must be in (0, {len(token_ids)}]")
    if any(origin not in ORIGINS for origin in origins[:valid_length]):
        raise ValueError(f"unknown origins; expected one of {ORIGINS}")
    if gold_token_ids is not None and len(gold_token_ids) != valid_length - 1:
        raise ValueError(f"gold_token_ids must have one entry per target ({valid_length - 1})")
    if token_labels is not None and len(token_labels) != len(token_ids):
        raise ValueError("token_labels must match token_ids length")
    array = None if logits is None else np.asarray(logits, dtype=np.float64)
    if array is not None and (array.ndim != 2 or array.shape[0] != len(token_ids)):
        raise ValueError("logits must have one vocabulary row per token position")

    records = []
    for inp in range(valid_length - 1):
        target = inp + 1
        token = int(token_ids[target])
        reference = None if gold_token_ids is None else int(gold_token_ids[inp])
        piece = piece_text.get(token, f"<id:{token}>")
        spans = piece_class_spans(piece, token_id=token, eos_id=eos_id)
        predicted = gold_margin = top_margin = correct = None
        if array is not None:
            predicted, gold_margin, top_margin = _scores(array[inp], reference, logits_kind)
            if reference is not None and origins[target] != "runtime":
                correct = predicted == reference
        label = token_labels[target] if token_labels else ("prompt" if origins[target] == "prompt" else "output")
        records.append(PositionRecord(
            sample_id, invocation, inp, target, token, predicted, correct, gold_margin, top_margin,
            primary_class(spans), spans, origins[target], decode_mode,
            token_label=label, role=_role(spans), digit_indices=_digit_indices(piece, spans),
            causal_target_position=target, logits_kind=logits_kind if array is not None else None,
        ))
    return records


def align_free_generation(
    *, sample_id: str, generated_token_ids: Sequence[int], expected_token_ids: Sequence[int] | None,
    piece_text: Mapping[int, str], eos_id: int | None, decode_mode: str,
    logits: np.ndarray | None = None, logits_kind: str = "raw", invocation: int = 0,
) -> list[PositionRecord]:
    """Align generated tokens to expected gold via deterministic edit distance.

    Ties prefer match/substitution, then deletion, then insertion. Insertions are runtime-aligned observations;
    deletions become records with no generated token, preserving the missing expected target explicitly.
    """
    if logits_kind not in ("raw", "constraint_masked"):
        raise ValueError("logits_kind must be 'raw' or 'constraint_masked'")
    generated = tuple(map(int, generated_token_ids))
    expected = None if expected_token_ids is None else tuple(map(int, expected_token_ids))
    score_rows = None if logits is None else np.asarray(logits, dtype=np.float64)
    if score_rows is not None and (score_rows.ndim != 2 or score_rows.shape[0] not in (len(generated), max(0, len(generated) - 1))):
        raise ValueError("generation logits must have one row per generated token or preceding context")
    if expected is None:
        alignment = [("generated", i, None) for i in range(len(generated))]
    else:
        n, m = len(expected), len(generated)
        dp = [[0] * (m + 1) for _ in range(n + 1)]
        back = [[""] * (m + 1) for _ in range(n + 1)]
        for i in range(1, n + 1): dp[i][0], back[i][0] = i, "delete"
        for j in range(1, m + 1): dp[0][j], back[0][j] = j, "insert"
        for i in range(1, n + 1):
            for j in range(1, m + 1):
                opts = [(dp[i-1][j-1] + (expected[i-1] != generated[j-1]), "match" if expected[i-1] == generated[j-1] else "substitute"),
                        (dp[i-1][j] + 1, "delete"), (dp[i][j-1] + 1, "insert")]
                dp[i][j], back[i][j] = min(opts, key=lambda item: (item[0], {"match":0,"substitute":0,"delete":1,"insert":2}[item[1]]))
        alignment = []
        i, j = n, m
        while i or j:
            op = back[i][j]
            if op in ("match", "substitute"):
                alignment.append((op, j-1, i-1)); i -= 1; j -= 1
            elif op == "delete": alignment.append((op, None, i-1)); i -= 1
            else: alignment.append((op, j-1, None)); j -= 1
        alignment.reverse()
    out = []
    for seq_i, (op, gen_i, gold_i) in enumerate(alignment):
        token = None if gen_i is None else generated[gen_i]
        gold = None if gold_i is None or expected is None else expected[gold_i]
        observed = token if token is not None else gold
        piece = piece_text.get(observed, f"<id:{observed}>")
        spans = piece_class_spans(piece, token_id=observed, eos_id=eos_id)
        predicted = gm = tm = correct = None
        if gold is not None and token is not None:
            correct = token == gold
        if score_rows is not None and gen_i is not None:
            row_i = gen_i if score_rows.shape[0] == len(generated) else gen_i - 1
            if row_i >= 0:
                predicted, gm, tm = _scores(score_rows[row_i], gold, logits_kind)
        out.append(PositionRecord(
            sample_id, invocation, -1 if gen_i is None else gen_i - 1, seq_i, gold, predicted, correct,
            gm, tm, primary_class(spans), spans, "runtime" if op == "insert" else "model", decode_mode,
            token_label="gold" if gen_i is None else "output", role=_role(spans),
            digit_indices=_digit_indices(piece, spans), causal_target_position=seq_i,
            logits_kind=logits_kind if score_rows is not None else None,
            alignment_status=op,
        ))
    return out
