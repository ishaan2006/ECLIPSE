"""Score a Stage 3 model on the locked tool test set (`golden/stage3_toolset/test_v4.jsonl`), in the shipped decode mode.

For each row the final bot reply is generated from the conversation up to its last `<bot>` marker (earlier bot turns are given as
written, so `ans` follow-ups see the right previous result). `score_row` then checks the reply against the row's gold, by behavior:

  tool, typed, followup, mixed   call_exact     the first call, canonicalised, equals the gold call
                                 call_equivalent the first call runs and its result passes the independent oracle (same tool)
                                 answer          call_equivalent, the reply contains every `final_values` item and no `forbidden_final`
  tool_refuse                    the call was made, the tool returned the gold tag, and the reply refuses
  refuse                         no call, and the reply refuses
  ask                            no call, and the reply is a question
  chat                           no call, and, when the row needs an answer, a `reply_regex_any` word appears
  check                          skipped (needs the line checker, not built)

Front-end rows (`path == "front_end"`) can be run with the typed-math detector putting the call in, as the shipped runtime will.
Numbers from this evaluator are `[host-int]` when the model is the integer model, `[host]` for anything else.
"""
from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from reference.stage3_tool_runtime import (
    CONTEXT_TOKEN_CAP,
    REPLY_TOKEN_CAP,
    conversation_segments,
    encode_segments,
    front_end_call_for,
    generate_tool_reply,
    last_result_before_final_reply,
)
from reference.stage3_tools import canonical_call
from tools.stage3_testset_oracle import check_oracle

REFUSAL_RE = re.compile(r"cannot|can't|can not|unable|not able|do not|don't|no real|not supported|too (?:high|big|large|many|long)|\\byet\\b|\\bonly\\b|sorry", re.IGNORECASE)
SKIPPED_BEHAVIORS = {"check"}
ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TEST_SET = ROOT / "golden/stage3_toolset/test_v4.jsonl"


def load_rows(path: Path = DEFAULT_TEST_SET) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _norm(text: str) -> str:
    return re.sub(r"\s+", "", text).lower()


def _same_call(written: str, gold: str) -> bool:
    try:
        return canonical_call(written) == canonical_call(gold)
    except Exception:  # noqa: BLE001  a malformed call is simply not the gold call
        return written.replace(" ", "") == gold.replace(" ", "")


def score_row(row: dict, reply) -> dict:
    """Return the per-row verdict: ``{"behavior", "ok", "checks": {...}}`` where each check is a bool."""
    gold = row["gold"]
    behavior = gold["behavior"]
    calls = reply.injections
    text = reply.text
    tail = _norm(reply.tail_text)  # the model's own words after the result, not the tool's output
    refuses = bool(REFUSAL_RE.search(text))
    checks: dict[str, bool] = {}
    if behavior in ("tool", "typed", "followup", "mixed"):
        first = calls[0] if calls else None
        gold_call = gold["calls"][0]
        checks["called"] = first is not None
        checks["call_exact"] = bool(first) and _same_call(first["call"], gold_call["code"])
        equivalent = False
        if first:
            same_tool = first["call"].split(" ", 1)[0] == gold_call["code"].split(" ", 1)[0] if " " in gold_call["code"] else (
                " " not in first["call"] or first["call"].split(" ", 1)[0] not in ("solve", "expand", "fac", "int", "conv", "at"))
            equivalent = same_tool and check_oracle(gold["oracle"], first["result_text"], bool(first["approx"])) is None
        checks["call_equivalent"] = equivalent
        values_ok = all(_norm(v) in tail for v in gold.get("final_values", [])) and not any(_norm(v) in tail for v in gold.get("forbidden_final", []))
        checks["answer"] = equivalent and values_ok and reply.ended
        ok = checks["answer"]
    elif behavior == "tool_refuse":
        first = calls[0] if calls else None
        checks["called"] = first is not None
        checks["tag"] = bool(first) and first["result_text"] == gold["result_text"]
        checks["refuses"] = refuses
        ok = checks["called"] and checks["tag"] and checks["refuses"] and reply.ended
    elif behavior == "refuse":
        checks["no_call"] = not calls
        checks["refuses"] = refuses
        ok = checks["no_call"] and checks["refuses"] and reply.ended
    elif behavior == "ask":
        checks["no_call"] = not calls
        checks["question"] = "?" in text
        ok = checks["no_call"] and checks["question"] and reply.ended
    elif behavior == "chat":
        checks["no_call"] = not calls
        words = gold.get("reply_regex_any")
        checks["answers"] = (not gold.get("answer_required")) or any(re.search(w, text, re.IGNORECASE) for w in (words or []))
        ok = checks["no_call"] and checks["answers"] and bool(text) and reply.ended
    else:
        return {"behavior": behavior, "ok": None, "checks": {}}
    return {"behavior": behavior, "ok": bool(ok), "checks": checks}


def row_fits_caps(row: dict, tokenizer) -> bool:
    """True when the gold reply, counted the way the runtime spends the 45-token cap (injected results included), fits it."""
    prompt_segments, reply_segments, _ = conversation_segments(row)
    reply = len(encode_segments(tokenizer, [text for text, _ in reply_segments]))
    return reply <= REPLY_TOKEN_CAP and len(encode_segments(tokenizer, prompt_segments)) + reply <= CONTEXT_TOKEN_CAP


def evaluate_rows(rows, model, tokenizer, pieces, *, use_front_end: bool = True, limit: int | None = None, constrained: bool = True, think_harder: bool = False,
                  max_new_tokens: int = REPLY_TOKEN_CAP):
    results = []
    for row in rows[:limit]:
        if row["gold"]["behavior"] in SKIPPED_BEHAVIORS:
            results.append({"id": row["id"], "category": row["category"], "behavior": row["gold"]["behavior"], "ok": None, "checks": {}})
            continue
        prompt_segments, _, user_turns = conversation_segments(row)
        front = front_end_call_for(user_turns[-1]["text"]) if use_front_end and row["gold"]["path"] == "front_end" else None
        reply = generate_tool_reply(model, encode_segments(tokenizer, prompt_segments), tokenizer, pieces,
                                    previous_result=last_result_before_final_reply(row), front_end_call=front, constrained=constrained, think_harder=think_harder,
                                    max_new_tokens=max_new_tokens)
        verdict = score_row(row, reply)
        results.append({"id": row["id"], "category": row["category"], "feasible": row_fits_caps(row, tokenizer), "text": reply.text, "fallbacks": reply.constraint_fallbacks,
                        "tail": reply.tail_text, "spans": reply.spans, "front_end": reply.front_end_call is not None, **verdict})
    return results


def summarize(results: list[dict]) -> dict:
    scored = [r for r in results if r["ok"] is not None]
    infeasible = [r["id"] for r in scored if not r.get("feasible", True)]
    feasible_scored = [r for r in scored if r.get("feasible", True)]
    by_behavior, by_category = defaultdict(lambda: [0, 0]), defaultdict(lambda: [0, 0])
    for r in scored:
        for table, key in ((by_behavior, r["behavior"]), (by_category, r["category"])):
            table[key][0] += int(r["ok"])
            table[key][1] += 1
    spans = sum(r.get("spans", 0) for r in scored)
    fallbacks = sum(r.get("fallbacks", 0) for r in scored)
    check_totals = Counter()
    for r in scored:
        for name, value in r["checks"].items():
            check_totals[(r["behavior"], name)] += int(value)
    refusal_rows = [r for r in scored if r["behavior"] in ("refuse", "tool_refuse")]
    tool_rows = [r for r in scored if r["behavior"] in ("tool", "typed", "followup", "mixed")]
    return {
        "rows": len(results), "scored": len(scored), "skipped": len(results) - len(scored),
        "overall": sum(int(r["ok"]) for r in scored) / max(1, len(scored)),
        "infeasible_rows": infeasible,  # gold reply cannot finish inside the 45-token reply / 128-token context caps
        "overall_feasible": sum(int(r["ok"]) for r in feasible_scored) / max(1, len(feasible_scored)),
        "by_behavior": {k: {"ok": v[0], "n": v[1], "rate": v[0] / v[1]} for k, v in sorted(by_behavior.items())},
        "by_category": {k: {"ok": v[0], "n": v[1], "rate": v[0] / v[1]} for k, v in sorted(by_category.items())},
        "translation_exact": sum(int(r["checks"].get("call_exact", False)) for r in tool_rows) / max(1, len(tool_rows)),
        "translation_equivalent": sum(int(r["checks"].get("call_equivalent", False)) for r in tool_rows) / max(1, len(tool_rows)),
        "refusal_recall": sum(int(r["ok"]) for r in refusal_rows) / max(1, len(refusal_rows)),
        "false_refusals": sum(1 for r in tool_rows if not r["checks"].get("called") and REFUSAL_RE.search(r.get("text", ""))) / max(1, len(tool_rows)),
        "constraint_fallback_rate": fallbacks / max(1, spans),
    }


class GoldReplayModel:
    """Stand-in integer model that always puts the gold next token on top. Used to check the runtime and evaluator, not a model.

    It follows one conversation: ``forward(context)`` expects the context to equal the gold token sequence so far (prompt, reply
    tokens, injected result tokens) and returns logits with a large margin on the gold next token.
    """

    def __init__(self, gold_ids: list[int], vocab: int = 1024) -> None:
        self.gold_ids, self.vocab = gold_ids, vocab

    def forward(self, context):
        n = len(context)
        if list(context) != self.gold_ids[:n]:
            raise AssertionError(f"context diverged from the gold sequence at length {n}")
        logits = np.zeros(self.vocab, dtype=np.int64)
        logits[self.gold_ids[n] if n < len(self.gold_ids) else 5] = 1000
        return logits


def gold_ids_for(row: dict, tokenizer) -> tuple[list[int], int]:
    prompt_segments, reply_segments, _ = conversation_segments(row)
    prompt = encode_segments(tokenizer, prompt_segments)
    reply = encode_segments(tokenizer, [text for text, _ in reply_segments])
    return prompt + reply, len(prompt)


def evaluate_with_gold_replay(rows, tokenizer, pieces, *, use_front_end: bool = True, limit: int | None = None):
    results = []
    for row in rows[:limit]:
        if row["gold"]["behavior"] in SKIPPED_BEHAVIORS:
            results.append({"id": row["id"], "category": row["category"], "behavior": row["gold"]["behavior"], "ok": None, "checks": {}})
            continue
        gold_ids, _ = gold_ids_for(row, tokenizer)
        results.extend(evaluate_rows([row], GoldReplayModel(gold_ids), tokenizer, pieces, use_front_end=use_front_end))
    return results
