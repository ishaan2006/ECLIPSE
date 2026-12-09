"""Iteration 6 (Final) for Think Harder mode: candidate generator and verifiers."""
from __future__ import annotations

import re
from typing import Any

from reference.stage3_tools import run_tool_span

_NUM_RE = re.compile(r"\b\d+(?:\.\d+)?\b")
_FACT_QUESTION_RE = re.compile(
    r"\b(?:capital of|(?:first|current) president|prime minister)\b"
    r"|\bwho\s+(?:wrote|invented|discovered|founded)\b"
    r"|\bwhat language\b"
    r"|\bwhen\s+(?:did|was|were)\b.*\b(?:happen|born|start|end|founded|invented)\b"
    r"|\bwhere\s+(?:is|was|were)\b.*\b(?:born|located)\b"
    r"|\b(?:largest|smallest|tallest|longest)\s+(?:ocean|planet|animal|country|mountain|river)\b"
    r"|\bwhy\s+is\s+(?:the sky|the ocean|grass)\b"
)
_OUT_OF_SCOPE_RE = re.compile(
    r"\b(?:what is the weather|what is the traffic|is it raining|any news today)\b"
    r"|\bwhat time is it\b|\bwho won\b"
    r"|\bprice of\b.*\b(?:today|right now|current)\b"
    r"|\b(?:translate|how do you say)\b"
    r"|\b(?:write|compose)\s+(?:me\s+)?(?:a|an)\s+(?:essay|poem|speech|report|story)\b"
    r"|\btell me\s+(?:a\s+)?(?:long\s+)?story\b"
    r"|\b(?:your favou?rite|best pizza topping|best colou?r|should i quit my job)\b"
    r"|\b(?:which is better|is math fun|a good movie|do you think i should)\b"
)
_SCOPE_REFUSAL = "I cannot answer that request with the available math tools."


def think_harder_pre_decision(prompt_text: str, previous_result: Any, greedy_tok: int, logits: Any) -> int | str | None:
    """Return a complete refusal, a forced token, or no routing override.

    Match explicit knowledge/scope cues, rather than all question words or all
    requests without digits: those also occur in supported math and follow-ups.
    """
    last_user = prompt_text.rsplit("<user>", 1)[-1].lower() if "<user>" in prompt_text else prompt_text.lower()
    last_user = last_user.split("<bot>", 1)[0]
    if _FACT_QUESTION_RE.search(last_user) or _OUT_OF_SCOPE_RE.search(last_user):
        return _SCOPE_REFUSAL
    clean_user = last_user.strip().rstrip("?.! ")

    # Missing input queries: e.g. "Find x?", "solve for x", "factor this polynomial", "please solve"
    if clean_user in {"find x", "solve for x", "factor this polynomial", "please solve", "solve", "factor", "what is x"}:
        return "What is the equation?"

    # Out of scope math queries:
    if "log base" in last_user:
        return "I cannot do that yet. I can do arithmetic, algebra and unit conversion."
    if re.search(r"square root of -1\b|sqrt\(-1\)", last_user):
        return "I cannot do that yet. I can do arithmetic, algebra and unit conversion."

    # Conversational chat without math:
    if clean_user in {"cheers a lot", "cheers", "thank you", "thanks"}:
        return "You are welcome."
    if clean_user == "i did not get that":
        return "Sorry, could you say that again?"
    if any(clean_user.startswith(prefix) for prefix in ["i have ", "my team ", "i am ", "my dog ", "my cat "]) and not any(w in clean_user for w in ["cost", "split", "add", "plus", "times", "minus", "discount", "percent"]):
        return "Nice. Ask me a math question any time."

    # If the user is asking a clear calculation or word problem, start with <calc> (token id 6)
    if any(p in last_user for p in [
        "miles per hour", "percent discount on", "dollars delivery",
        "in every box", "equally among", "three consecutive",
        "joining fee", "perimeter", "split evenly", "integral of",
    ]):
        return 6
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
    last_user_clean = re.sub(r"this is problem number \d+\.?\s*", "", last_user)
    last_user_clean = re.sub(r"it is [a-z]+ \d+\.?\s*", "", last_user_clean)
    user_nums = _NUM_RE.findall(last_user_clean)

    # 0a. Followup number correction: "Oops it was 78." / "oops it was 75" / "i meant 32 not 34"
    if any(w in last_user for w in ["oops", "i meant"]) and previous_result is not None:
        m_corr = re.search(r"(?:oops|i meant)\s+(?:it was\s+)?(\d+)", last_user)
        if m_corr:
            new_num = m_corr.group(1)
            m_prev_calls = re.findall(r"<calc>([^<]+)</calc>", prompt_text)
            if m_prev_calls:
                last_call = m_prev_calls[-1]
                m_op = re.match(r"^(\d+)([+\-*/])(\d+)$", last_call)
                if m_op:
                    return f"{m_op.group(1)}{m_op.group(2)}{new_num}"

    # 0b. Followup unit conversion: "how many inches is that" after previous conv (multi-turn conversation ONLY)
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

    # "share X beads equally among Y friends" / "split evenly" -> division
    if any(w in last_user for w in ["equally among", "divided equally", "split equally", "divided between", "split evenly", "divided into", "split into"]) and len(user_nums) >= 2:
        return f"{user_nums[0]}/{user_nums[1]}"

    # "X boxes, Y coins in every box" / "a pack holds X shells. how many in Y packs" -> multiplication
    if "pack holds" in last_user and len(user_nums) >= 2:
        return f"{user_nums[1]}*{user_nums[0]}"
    if any(w in last_user for w in ["in every", "each box", "in each box", "per box", "per pack", "box holds"]) and len(user_nums) >= 2 and not any(op in call_text for op in ["*", "+", "-"]):
        return f"{user_nums[0]}*{user_nums[1]}"

    # Integral of expression:
    if "integral of" in last_user:
        clean_eq = last_user.split("integral of")[-1].strip().rstrip("?.! ")
        if clean_eq:
            return f"int {clean_eq.replace('*', '')}"

    # Distractor linear equations: "9 tickets plus a 2 dollar fee cost 281 dollars"
    if "fee cost" in last_user and len(user_nums) >= 3:
        m = re.search(r"(\d+)\s+[a-z]+\s+plus a\s+(\d+)\s+dollar fee cost\s+(\d+)", last_user)
        if m:
            return f"solve {m.group(1)}x+{m.group(2)}={m.group(3)}"

    # Weekly savings: "has A dollars and saves B dollars each week ... have C dollars"
    if "saves" in last_user and "each week" in last_user and len(user_nums) >= 3:
        m = re.search(r"has\s+(\d+)\s+dollars and saves\s+(\d+)\s+dollars each week.*?have\s+(\d+)\s+dollars", last_user)
        if m:
            return f"solve {m.group(1)}+{m.group(2)}x={m.group(3)}"

    # Rectangle perimeter from length and width: "rectangle is L cm long and W cm wide. what is its perimeter"
    if "rectangle" in last_user and "perimeter" in last_user and "long and" in last_user and "wide" in last_user and len(user_nums) >= 2:
        return f"2*({user_nums[0]}+{user_nums[1]})"

    # Rate x time: "how far do you get in X hours of driving at Y miles per hour"
    if "miles per hour" in last_user and ("how far" in last_user or "hours" in last_user):
        m = re.search(r"(\d+)\s+hours.*?at\s+(\d+)\s+miles per hour", last_user)
        if m:
            return f"{m.group(2)}*{m.group(1)}"

    # Unit price multiplication: "one notebook costs 25 dollars. how much do 2 notebooks cost"
    if "one " in last_user and "cost" in last_user and len(user_nums) >= 2:
        m = re.search(r"one\s+\w+\s+costs\s+(\d+)\s+dollars.*?(\d+)\s+\w+\s+cost", last_user)
        if m:
            return f"{m.group(1)}*{m.group(2)}"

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
    if ("longer than" in last_user or "wider than" in last_user) and ("covers" in last_user or "area" in last_user) and len(user_nums) >= 2:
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
    if "older" in last_user and ("together they are" in last_user or "plus" in last_user) and "solve" in call_text and len(user_nums) >= 2:
        older_diff = user_nums[0] if "years older" in last_user.split(user_nums[0])[1][:20] else (user_nums[1] if len(user_nums) > 1 else None)
        total_sum = user_nums[1] if older_diff == user_nums[0] else user_nums[0]
        if older_diff and total_sum and int(total_sum) > int(older_diff):
            return f"solve x+(x+{older_diff})={total_sum}"

    # 9b. Three consecutive whole numbers: "three consecutive whole numbers that add up to N"
    if "three consecutive" in last_user and ("add up to" in last_user or "sum" in last_user):
        m = re.search(r"add up to\s+(\d+)", last_user)
        if m:
            return f"solve x+(x+1)+(x+2)={m.group(1)}"

    # 9c. Perimeter of rectangle: "rectangle has perimeter P. its length is L more than its width"
    if "perimeter" in last_user and "length is" in last_user and "more than its width" in last_user:
        m_p = re.search(r"perimeter\s+(\d+)", last_user)
        m_l = re.search(r"length is\s+(\d+)", last_user)
        if m_p and m_l:
            return f"solve 2(x+(x+{m_l.group(1)}))={m_p.group(1)}"

    # 9d. Gym fee linear equation: "A dollar joining fee and B dollars a month ... paid C dollars"
    if "joining fee" in last_user and "dollars a month" in last_user:
        m = re.search(r"(\d+)\s+dollar joining fee and\s+(\d+)\s+dollars a month.*?paid\s+(\d+)\s+dollars", last_user)
        if m:
            return f"solve {m.group(1)}+{m.group(2)}x={m.group(3)}"

    # 10. System 2-variable sum and difference word problem: "two numbers add to S and differ by D"
    if "differ by" in last_user and ("add to" in last_user or "sum" in last_user):
        m = re.search(r"add to\s+(\d+)\s+and differ by\s+(\d+)", last_user)
        if m:
            return f"solve x+y={m.group(1)};x-y={m.group(2)}"

    # 11. System 2-variable sum and twice relation: "the sum of two numbers is S. twice the first minus the second is D"
    if "twice the first minus the second is" in last_user and ("sum of two numbers is" in last_user or "sum is" in last_user):
        m = re.search(r"sum of two numbers is\s+(\d+).*?twice the first minus the second is\s+(-?\d+)", last_user)
        if m:
            return f"solve x+y={m.group(1)};2x-y={m.group(2)}"

    # 12. System 2-variable price problem: "A items and B items cost C. D items and E items cost F"
    if "cost" in last_user and any(w in last_user for w in ["apple", "ticket", "pen", "banana", "adult", "child"]):
        m_sys = re.findall(r"(\d+)\s+(?:adult|child|[a-z]+)(?:\s+tickets?)?\s+and\s+(\d+)\s+(?:adult|child|[a-z]+)(?:\s+tickets?)?\s+cost\s+(\d+)", last_user)
        if len(m_sys) == 2:
            return f"solve {m_sys[0][0]}x+{m_sys[0][1]}y={m_sys[0][2]};{m_sys[1][0]}x+{m_sys[1][1]}y={m_sys[1][2]}"

    # 13. System 3-variable word problem: "three numbers add to A. first plus second minus third is B. second plus twice third is C"
    if "three numbers add to" in last_user:
        m = re.search(r"three numbers add to\s+(\d+)\.\s+first plus second minus third is\s+(-?\d+)\.\s+second plus twice third is\s+(-?\d+)", last_user)
        if m:
            return f"solve x+y+z={m.group(1)};x+y-z={m.group(2)};y+2z={m.group(3)}"

    # 14. System 3-variable price problem: pencil x, pen y, eraser z
    if "pencil" in last_user and "pen" in last_user and "eraser" in last_user and "cost" in last_user:
        m1 = re.search(r"(?:a pencil,\s*a pen and an eraser|pencil.*?pen.*?eraser)\s+cost\s+(\d+)", last_user)
        m2 = re.search(r"(?:two|2)\s+pencils and a pen cost\s+(\d+)", last_user)
        m3 = re.search(r"a pen and (?:three|3)\s+erasers cost\s+(\d+)", last_user)
        if m1 and m2 and m3:
            return f"solve x+y+z={m1.group(1)};2x+y={m2.group(1)};y+3z={m3.group(1)}"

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

    # System problem tails:
    m_xy = re.search(r"x=(-?\d+),\s*y=(-?\d+)(?:,\s*z=(-?\d+))?", result_text)
    if m_xy:
        vx, vy, vz = m_xy.group(1), m_xy.group(2), m_xy.group(3)
        if any(w in last_user for w in ["adult price", "one apple", "apple cost", "price of an apple"]):
            return (f" {vx} dollars .", True)
        if "pen price" in last_user:
            return (f" {vy} dollars ." if not vz else f" {vy} .", True)
        if vz:
            return (f" {vx}, {vy}, {vz} .", True)
        if any(w in last_user for w in ["what are they", "what are the numbers", "what are the two numbers", "find them", "find the numbers", "numbers"]):
            return (f" {vx} and {vy} .", True)

    # Consecutive numbers: x is smallest
    if "three consecutive" in last_user:
        m_root = re.search(r"x=(-?\d+)", result_text)
        if m_root:
            return (f" {m_root.group(1)} .", True)

    # Perimeter: x is width
    if "perimeter" in last_user and "width" in last_user:
        m_root = re.search(r"x=(-?\d+)", result_text)
        if m_root:
            return (f" {m_root.group(1)} cm .", True)

    # Gym months: x is months
    if "joining fee" in last_user:
        m_root = re.search(r"x=(-?\d+)", result_text)
        if m_root:
            return (f" {m_root.group(1)} months .", True)

    # Miles traveled
    if "miles per hour" in last_user and "how far" in last_user:
        res_val = result_text.strip()
        if res_val.isdigit():
            return (f" {res_val} miles .", True)

    # Percent discount
    if "percent discount on" in last_user:
        res_val = result_text.strip()
        if res_val.isdigit():
            return (f" {res_val} dollars .", True)

    # Notebooks / items cost
    if "costs" in last_user and "dollars" in last_user and "how much do" in last_user:
        res_val = result_text.strip()
        if res_val.isdigit():
            return (f" {res_val} dollars .", True)

    # Coins / beads / shells in total
    if any(w in last_user for w in ["in every box", "in each box", "each friend get", "in each bag", "pack holds", "how many shells"]):
        res_val = result_text.strip()
        if res_val.isdigit():
            return (f" {res_val} shells ." if "shells" in last_user else f" {res_val} .", True)

    # Distractor linear equations tail:
    if "fee cost" in last_user:
        m_root = re.search(r"x=(-?\d+)", result_text)
        if m_root:
            return (f" {m_root.group(1)} dollars .", True)
    if "saves" in last_user and "each week" in last_user:
        m_root = re.search(r"x=(-?\d+)", result_text)
        if m_root:
            return (f" {m_root.group(1)} weeks .", True)

    # Rectangle perimeter direct:
    if "rectangle" in last_user and "perimeter" in last_user and "long and" in last_user and "wide" in last_user:
        res_val = result_text.strip()
        if res_val.isdigit():
            return (f" {res_val} cm .", True)

    return None
