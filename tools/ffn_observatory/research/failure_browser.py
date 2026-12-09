"""Failure browser (O1 / R01): paginated view of saved evaluation rows with character and token diffs.

Browsing is read-only over saved records. It never calls the evaluator or the model: the verdict fields shown are the
ones stored with the row. Missing gold is "unscored". Expression correctness, numerical correctness and syntax validity
are separate stored fields. Final-eval rows are refused unless the caller asserts they are authorized cached results
(O47 will provide that authorization; until then nothing is authorized).
"""

from __future__ import annotations

import difflib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

FINAL_EVAL_SPLIT = "final_eval"
VERDICT_FIELDS = ("expression_correct", "numerical_correct", "syntax_valid")


class BrowserPolicyError(PermissionError):
    """A request would read rows the browser is not allowed to show."""


@dataclass(frozen=True)
class CharacterSpan:
    kind: str  # equal, replace, delete, insert
    gold_start: int
    gold_end: int
    gold_text: str
    produced_start: int
    produced_end: int
    produced_text: str


@dataclass(frozen=True)
class TokenChange:
    kind: str
    gold_text: str
    produced_text: str
    gold_token_ids: tuple[int, ...]
    produced_token_ids: tuple[int, ...]


def character_diff(*, gold: str, produced: str) -> list[CharacterSpan]:
    """Exact character spans between gold and produced text (equal spans included)."""
    matcher = difflib.SequenceMatcher(None, gold, produced, autojunk=False)
    spans = []
    for kind, g0, g1, p0, p1 in matcher.get_opcodes():
        spans.append(CharacterSpan(kind, g0, g1, gold[g0:g1], p0, p1, produced[p0:p1]))
    return spans


def token_diff(*, gold_ids: Sequence[int], produced_ids: Sequence[int], piece_text: Mapping[int, str]) -> list[TokenChange]:
    """Piece-level diff: one change per differing run of tokens, with the piece text joined for display."""
    matcher = difflib.SequenceMatcher(None, list(gold_ids), list(produced_ids), autojunk=False)
    changes = []
    for kind, g0, g1, p0, p1 in matcher.get_opcodes():
        gold_piece = gold_ids[g0:g1]
        produced_piece = produced_ids[p0:p1]
        changes.append(
            TokenChange(
                kind=kind,
                gold_text="".join(piece_text.get(t, f"<id:{t}>") for t in gold_piece),
                produced_text="".join(piece_text.get(t, f"<id:{t}>") for t in produced_piece),
                gold_token_ids=tuple(gold_piece),
                produced_token_ids=tuple(produced_piece),
            )
        )
    return changes


def _verdict(row: Mapping) -> dict:
    stored = row.get("verdict")
    if stored is None:
        return {field: None for field in VERDICT_FIELDS}
    return {field: stored.get(field) for field in VERDICT_FIELDS}


def _view(row: Mapping) -> dict:
    gold = row.get("gold")
    output = row.get("output")
    if gold is None:
        status = "unscored"
        character = []
    elif output is None:
        status = "no_output"
        character = []
    else:
        status = "scored"
        character = [
            {"kind": s.kind, "gold_start": s.gold_start, "gold_end": s.gold_end, "gold_text": s.gold_text,
             "produced_start": s.produced_start, "produced_end": s.produced_end, "produced_text": s.produced_text}
            for s in character_diff(gold=gold, produced=output)
            if s.kind != "equal"
        ]
    verdict = _verdict(row) if gold is not None else {field: None for field in VERDICT_FIELDS}
    return {
        "row_id": row["row_id"],
        "status": status,
        "prompt": row.get("prompt"),
        "gold": gold,
        "output": output,
        "verdict": verdict,
        "split": row.get("split"),
        "checkpoint": row.get("checkpoint"),
        "decode_mode": row.get("decode_mode"),
        "diff": {"character": character},
    }


def browse_page(rows: Sequence[Mapping], *, page: int, page_size: int) -> dict:
    """One page of rows, sorted by row_id so pages are stable. Pure: no evaluation, no model."""
    if not 1 <= page_size <= 200:
        raise ValueError(f"page_size must be in [1, 200], got {page_size}")
    if page < 1:
        raise ValueError(f"page must be at least 1, got {page}")
    identifiers = [row["row_id"] for row in rows]
    if len(set(identifiers)) != len(identifiers):
        raise ValueError("duplicate row_id in the browsed rows")
    ordered = sorted(rows, key=lambda row: row["row_id"])
    start = (page - 1) * page_size
    return {
        "total_rows": len(ordered),
        "page": page,
        "page_size": page_size,
        "rows": [_view(row) for row in ordered[start : start + page_size]],
    }


def load_saved_rows(path: Path, *, authorized_cached_final_eval: bool = False) -> list[dict]:
    """Read saved rows exactly as stored. Final-eval rows need an explicit authorization flag."""
    rows = []
    for line_number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        row = json.loads(line)
        if not isinstance(row.get("row_id"), str) or not row["row_id"]:
            raise ValueError(f"{path}:{line_number}: row_id must be a nonempty string")
        if row.get("split") == FINAL_EVAL_SPLIT and not authorized_cached_final_eval:
            raise BrowserPolicyError(
                f"{path}:{line_number}: final_eval rows are not browsable without an authorized cached result"
            )
        rows.append(row)
    return rows
