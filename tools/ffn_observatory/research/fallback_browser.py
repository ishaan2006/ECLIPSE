"""F58 / R58: inspect constrained-decoding fallback records and rate invariant."""

from __future__ import annotations

from collections.abc import Iterable, Mapping

FALLBACK_ALARM_RATE = 0.05


def browse_fallbacks(rows: Iterable[Mapping]) -> dict:
    """Index every fallback and summarize decision and affected-row rates.

    Each input row has row_id, decode_mode, decision_steps, and a fallbacks
    list. Outside-expression decisions must not be included in decision_steps.
    """
    indexed = []
    opportunities = fallback_count = affected = row_count = 0
    modes: dict[str, dict[str, int]] = {}
    for row in rows:
        row_count += 1
        row_id = row.get("row_id")
        mode = str(row.get("decode_mode", "unspecified"))
        decisions = row.get("decision_steps")
        fallbacks = row.get("fallbacks")
        if not isinstance(decisions, int) or decisions < 0:
            raise ValueError("decision_steps must be a non-negative integer")
        if not isinstance(fallbacks, list):
            raise TypeError("fallbacks must be a list")
        if len(fallbacks) > decisions:
            raise ValueError("fallback count exceeds constrained-decision opportunities")
        opportunities += decisions
        fallback_count += len(fallbacks)
        affected += bool(fallbacks)
        mode_summary = modes.setdefault(mode, {"rows": 0, "decision_steps": 0, "fallback_decisions": 0})
        mode_summary["rows"] += 1
        mode_summary["decision_steps"] += decisions
        mode_summary["fallback_decisions"] += len(fallbacks)
        for index, fallback in enumerate(fallbacks):
            if not isinstance(fallback, Mapping):
                raise TypeError("each fallback must be an object")
            indexed.append({
                "row_id": row_id,
                "decode_mode": mode,
                "fallback_index": index,
                "reason": fallback.get("reason"),
                "state": fallback.get("state", fallback.get("parser_state")),
                "allowed_set": fallback.get("allowed_candidates", fallback.get("allowed_token_ids", [])),
                "chosen_token": fallback.get("chosen", fallback.get("chosen_token")),
                "position": fallback.get("position"),
            })
    rate = None if opportunities == 0 else fallback_count / opportunities
    return {
        "feature": "F58",
        "rows": row_count,
        "decision_opportunities": opportunities,
        "fallback_decisions": fallback_count,
        "fallback_rate": rate,
        "affected_rows": affected,
        "affected_row_rate": None if row_count == 0 else affected / row_count,
        "alarm_above_5_percent": None if rate is None else rate > FALLBACK_ALARM_RATE,
        "small_sample": opportunities < 20,
        "by_decode_mode": modes,
        "fallbacks": indexed,
    }
