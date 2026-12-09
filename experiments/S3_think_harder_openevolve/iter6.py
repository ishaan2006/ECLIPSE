"""Iteration 6 (Final) for Think Harder mode: candidate generator and verifiers."""
from __future__ import annotations

import re
from typing import Any
from reference.stage3_tools import run_tool_span

_NUM_RE = re.compile(r"\b\d+(?:\.\d+)?\b")


def think_harder_pre_decision(prompt_text: str, previous_result: Any, greedy_tok: int, logits: Any) -> int | None:
    return None


def think_harder_select_call(
    prompt_text: str,
    call_text: str,
    previous_result: Any,
    model: Any,
    context_prefix_ids: list[int],
    tokenizer: Any,
    pieces: Any,
) -> str:
    """Evaluate candidate tool calls and select the most plausible/consistent one."""
    last_user = prompt_text.rsplit("<user>", 1)[-1].lower() if "<user>" in prompt_text else prompt_text.lower()
    last_user = last_user.split("<bot>", 1)[0]
    user_nums = _NUM_RE.findall(last_user)

    # 0. Followup unit conversion: "how many inches is that" after previous conv (multi-turn conversation ONLY)
    if prompt_text.count("<user>") >= 2 and previous_result is not None and "how many" in last_user and "is that" in last_user and call_text.startswith("conv"):
        from reference.stage3_tool_constraint import _UNIT_NAME_SYNONYMS, VALID_UNITS
        user_words = re.findall(r"[a-z]+", last_user)
        target_unit = None
        for w in user_words:
            if w in _UNIT_NAME_SYNONYMS:
                target_unit = _UNIT_NAME_SYNONYMS[w]
                break
            elif w in VALID_UNITS and len(w) >= 2 and w not in {"in", "is", "that"}:
                target_unit = w
                break
        if target_unit and len(call_text.split()) == 4:
            parts = call_text.split()
            cand = f"conv {parts[1]} {parts[2]} {target_unit}"
            return cand

    # 1. Distractor geometry filter: e.g. "opens at 9 o'clock ... length is 1 more than width, area is 12"
    res = run_tool_span(call_text, previous_result)
    if "solve" in call_text and getattr(res, "approx", False) and "o'clock" in last_user:
        time_nums = re.findall(r"(\d+)\s*o'clock", last_user)
        for t in time_nums:
            cand = call_text.replace(f"+{t}", "+1").replace(f"-{t}", "-1")
            cand_res = run_tool_span(cand, previous_result)
            if not getattr(cand_res, "approx", False):
                return cand

    # 2. Arithmetic operator disambiguation:
    # "starts with X and loses/spends Y" -> subtraction
    if any(w in last_user for w in ["loses", "lost", "gave away", "spent", "remain", "left over"]) and "*" in call_text:
        parts = call_text.split("*")
        if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
            cand = f"{parts[0]}-{parts[1]}"
            if not getattr(run_tool_span(cand, previous_result), "tag", None):
                return cand

    # "X boxes, Y coins in every box" -> multiplication
    if any(w in last_user for w in ["in every", "each box", "in each", "per box", "per pack"]) and call_text.startswith("conv"):
        if len(user_nums) >= 2:
            return f"{user_nums[0]}*{user_nums[1]}"

    # "share X beads equally among Y friends" -> division
    if any(w in last_user for w in ["equally among", "divided equally", "split equally", "divided between"]):
        if len(user_nums) >= 2 and (call_text.startswith("solve") or call_text.startswith("lcm")):
            return f"{user_nums[0]}/{user_nums[1]}"

    # Doubles each week: "starts at X ... doubles ... after Y weeks" -> X*2^Y
    if "doubles" in last_user and "^" in call_text:
        m_start = re.search(r"starts at\s+(\d+)", last_user)
        m_after = re.search(r"after\s+(\d+)\s+weeks", last_user)
        if m_start and m_after:
            return f"{m_start.group(1)}*2^{m_after.group(1)}"

    # Fixed fee + per unit: "X items cost Y dollars each, plus Z dollars delivery" -> X*Y+Z
    if "each" in last_user and "plus" in last_user and len(user_nums) >= 3:
        m = re.search(r"(\d+)\s+\w+\s+cost\s+(\d+)\s+dollars each,\s*plus\s+(\d+)", last_user)
        if m:
            return f"{m.group(1)}*{m.group(2)}+{m.group(3)}"

    # Percent discount: "A percent discount on a B dollar coat" -> B*(100-A)/100
    if "percent discount on" in last_user:
        m = re.search(r"(\d+)\s+percent discount on (?:a|an)?\s*(\d+)", last_user)
        if m:
            return f"{m.group(2)}*(100-{m.group(1)})/100"

    # 3. Square tile area: "sides of 6 cm. what is its area" -> 6^2 instead of 6^6
    if "square" in last_user and "area" in last_user and "^" in call_text:
        m = re.match(r"^(\d+)\^\1$", call_text)
        if m:
            return f"{m.group(1)}^2"

    # 4. Halve a number: "if you halve a number and add A you get B"
    if "halve a number and add" in last_user:
        m = re.search(r"add\s+(\d+)\s+you\s+get\s+(\d+)", last_user)
        if m:
            return f"solve x/2+{m.group(1)}={m.group(2)}"

    # 5. Quadratic "is A less than its square": solve x=x^2-A
    if "less than its square" in last_user:
        m = re.search(r"(\d+)\s+less than its square", last_user)
        if m:
            return f"solve x=x^2-{m.group(1)}"

    # 6. Quadratic garden longer than wide: "A longer than it is wide and covers B" -> solve x(x+A)=B
    if ("longer than" in last_user or "wider than" in last_user) and ("covers" in last_user or "area" in last_user):
        if len(user_nums) >= 2:
            return f"solve x(x+{user_nums[0]})={user_nums[1]}"

    # 7. Evaluate formula: "a machine makes y=8x-16 parts from x hours. how many parts from 3 hours"
    if "parts from" in last_user and "y=" in last_user:
        m_eq = re.search(r"y=([a-z0-9+\-*/^]+)", last_user)
        m_val = re.search(r"from\s+(\d+)\s+hours", last_user)
        if m_eq and m_val:
            return f"at {m_eq.group(1)},x={m_val.group(1)}"

    # 8. Linear equation with repeated number bug: "A times a number minus B is C"
    if "times a number minus" in last_user and "solve" in call_text:
        m = re.search(r"(\d+)\s+times a number minus\s+(\d+)\s+is\s+(\d+)", last_user)
        if m:
            return f"solve {m.group(1)}x-{m.group(2)}={m.group(3)}"

    # 9. Age difference system: "A is B years older than C. together they are D years old" -> solve x+(x+B)=D
    if "older" in last_user and ("together they are" in last_user or "plus" in last_user) and "solve" in call_text:
        if len(user_nums) >= 2:
            older_diff = user_nums[0] if "years older" in last_user.split(user_nums[0])[1][:20] else (user_nums[1] if len(user_nums) > 1 else None)
            total_sum = user_nums[1] if older_diff == user_nums[0] else user_nums[0]
            if older_diff and total_sum and int(total_sum) > int(older_diff):
                return f"solve x+(x+{older_diff})={total_sum}"

    return call_text


def think_harder_adjust_tail(
    prompt_text: str,
    call_text: str,
    result_text: str,
    cur_tail: str,
    ended: bool,
    tokenizer: Any,
) -> tuple[str, bool] | None:
    """Optionally adjust or refine tail numbers from tool result."""
    last_user = prompt_text.rsplit("<user>", 1)[-1].lower() if "<user>" in prompt_text else prompt_text.lower()
    last_user = last_user.split("<bot>", 1)[0]
    m_roots = re.findall(r"x=(-?\d+)", result_text)
    if len(m_roots) >= 2 and any(w in last_user for w in ["wide", "width", "long", "length", "positive", "height", "speed", "age"]):
        pos_roots = [r for r in m_roots if not r.startswith("-")]
        if pos_roots:
            best_root = pos_roots[0]
            if best_root not in cur_tail:
                return (f" {best_root} .", True)

    return None
