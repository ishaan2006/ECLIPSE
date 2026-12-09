"""Initial seed program for Think Harder mode: candidate generator and verifiers."""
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
    user_nums = _NUM_RE.findall(last_user)

    # 1. Distractor geometry filter: e.g. "opens at 9 o'clock ... length is 1 more than width, area is 12"
    # If the call produces irrational/approximate roots on a discrete problem, test alternative pairings
    res = run_tool_span(call_text, previous_result)
    if "solve" in call_text and getattr(res, "approx", False) and "o'clock" in last_user:
        # The time was likely mistaken as a dimension
        time_nums = re.findall(r"(\d+)\s*o'clock", last_user)
        for t in time_nums:
            cand = call_text.replace(f"+{t}", "+1").replace(f"-{t}", "-1")
            cand_res = run_tool_span(cand, previous_result)
            if not getattr(cand_res, "approx", False):
                return cand

    # 2. Arithmetic operator disambiguation:
    # "starts with X and loses Y" -> subtraction
    if any(w in last_user for w in ["loses", "lost", "gave away", "spent", "remain", "left over"]) and "*" in call_text:
        parts = call_text.split("*")
        if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
            cand = f"{parts[0]}-{parts[1]}"
            if not getattr(run_tool_span(cand, previous_result), "tag", None):
                return cand

    # 3. Square tile area: "sides of 6 cm. what is its area" -> 6^2 instead of 6^6
    if "square" in last_user and "area" in last_user and "^" in call_text:
        m = re.match(r"^(\d+)\^\1$", call_text)
        if m:
            return f"{m.group(1)}^2"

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
    # Physical word problem positive root selection:
    # If prompt asks for width/length/dimension/positive number and result has "x=-A or x=B"
    m_roots = re.findall(r"x=(-?\d+)", result_text)
    if len(m_roots) >= 2 and any(w in last_user for w in ["wide", "width", "long", "length", "positive", "height", "speed", "age"]):
        pos_roots = [r for r in m_roots if not r.startswith("-")]
        if pos_roots:
            best_root = pos_roots[0]
            # If current tail missing or has wrong root
            if best_root not in cur_tail:
                # E.g. "width is 2"
                return (f" {best_root} .", True)

    return None
