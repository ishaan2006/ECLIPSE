"""Torch-free Stage 3 tool runtime: prompt segments, tool-span injection and the decode loop for the seven tools.

The training loader (`train/stage3_dataset.py`) and the evaluator (`reference/stage3_tool_eval.py`) both use `split_calc_spans` and
`conversation_segments`, so a prompt is built exactly the way training encoded it: every piece is encoded on its own, and
SentencePiece starts each piece with token 929. `reference/stage3_chat_runtime.py` is the older integer-only runtime; it stays as it
is because the shipped goldens depend on it.

Decode mode, in order of what happens at each step:
1. Outside a `<calc>` span the next token is the argmax of the integer logits (lowest id on a tie).
2. After `<calc>` a `ToolSpanConstraint` limits the tokens to those the call grammar allows, and `select_token` picks among them.
   If no token is allowed the span finishes unconstrained and the fallback is counted (more than 5% of spans means a hidden bug).
3. At `</calc>` the call text runs through `run_tool_span` (with the last result, so `ans` works) and `injected_text` is put into the
   context, including its leading 929, which is the training sequence. Injected tokens spend the same 45-token reply cap.
4. Optional front end: if the typed-math detector recognises the prompt, the call and its result are put in without asking the model.
"""
from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np

from reference.stage3_tool_constraint import EXTENSION_BONUS, ToolSpanConstraint, piece_text
from reference.stage3_tools import ToolResult, detect_typed_math, run_tool_span, typed_call

END_TOKEN_ID = 5
CALC_OPEN_ID = 6
CALC_CLOSE_ID = 7
REPLY_TOKEN_CAP = 45
CONTEXT_TOKEN_CAP = 128
CALC_CALL_RE = re.compile(r"(<calc>([^<]*)</calc>)")
LEGACY_RESULT_RE = re.compile(r"(ERR|-?\d+)")
_RESULT_VAL_RE = re.compile(r"-?\d+(?:/\d+|\.\d+)?")
_TAIL_PREFIX_RE = re.compile(r"(?:^|\s)(-?\d+(?:/\d*|\.\d*)?)$")


class IntegerModel(Protocol):
    def forward(self, token_ids: Sequence[int]) -> np.ndarray: ...


def split_calc_spans(text: str, previous: ToolResult | None = None):
    """Split a bot reply into ``(text before, call with tags, injected result)`` pieces, the remaining text and the last result.

    The injected result is what the reference tools return for the call (``previous`` is the last result earlier in the
    conversation, which ``ans`` refers to), so any tool result is masked exactly as the runtime injects it. If the text after
    ``</calc>`` does not start with it (rows written for the old integer-only evaluator), the old ``ERR|integer`` pattern is used.
    """
    pieces = []
    cursor = 0
    last = previous
    for match in CALC_CALL_RE.finditer(text):
        if match.start() < cursor:
            continue
        result = run_tool_span(match.group(2), last)
        last = result
        injected = result.injected_text
        end = match.end()
        if not text.startswith(injected, end):
            from reference.stage3_tools_v2 import run_tool_span_v2

            v2_res = run_tool_span_v2(match.group(2), previous)
            if v2_res.code == "OK" and text.startswith(v2_res.injected_text, end):
                result = v2_res
                last = v2_res
                injected = v2_res.injected_text
            else:
                legacy = LEGACY_RESULT_RE.match(text, end)
                injected = legacy.group(1) if legacy else ""
        pieces.append((text[cursor:match.start()], match.group(1), injected))
        cursor = end + len(injected)
    return pieces, text[cursor:], last


def style_token(style: str) -> str:
    return "<ste>" if style == "ste" else "<normal>"


def conversation_segments(conversation: dict[str, Any]) -> tuple[list[str], list[tuple[str, bool]], list[dict]]:
    """Segments in training-encoder order for a conversation whose last turn is the bot reply under test.

    Returns ``(prompt_segments, reply_segments, user_turns)``: the segments up to and including the final ``<bot>``; the final
    reply as ``(segment, is_injected)`` pairs ending in ``<end>``; and the user turns (for the front end).
    """
    turns = conversation["turns"]
    last_bot = max(i for i, t in enumerate(turns) if t["role"] == "bot")
    active = conversation.get("style", "normal")
    segments = [style_token(active)]
    pending = False
    previous: ToolResult | None = None
    reply: list[tuple[str, bool]] = []
    for index, turn in enumerate(turns[: last_bot + 1]):
        if turn["role"] == "user":
            segments.append(f"<user>{turn['text']}")
            if turn.get("style_after") in ("ste", "normal"):
                active = turn["style_after"]
                pending = True
            continue
        if pending:
            segments.append(style_token(active))
            pending = False
        segments.append("<bot>")
        pieces, rest, previous = split_calc_spans(turn["text"], previous)
        target = reply if index == last_bot else None
        for before, call, injected in pieces:
            for text, injected_flag in ((before, False), (call, False), (injected, True)):
                if text:
                    (target.append((text, injected_flag)) if target is not None else segments.append(text))
        if rest:
            (target.append((rest, False)) if target is not None else segments.append(rest))
        if target is not None:
            target.append(("<end>", False))
        else:
            segments.append("<end>")
    return segments, reply, [t for t in turns[:last_bot] if t["role"] == "user"]


def last_result_before_final_reply(conversation: dict[str, Any]) -> ToolResult | None:
    """The tool result `ans` refers to when the final reply starts."""
    previous = None
    turns = conversation["turns"]
    last_bot = max(i for i, t in enumerate(turns) if t["role"] == "bot")
    for turn in turns[:last_bot]:
        if turn["role"] == "bot":
            _, _, previous = split_calc_spans(turn["text"], previous)
    return previous


def encode_segments(tokenizer, segments: Sequence[str]) -> list[int]:
    ids: list[int] = []
    for segment in segments:
        ids.extend(int(v) for v in tokenizer.encode(segment, out_type=int))
    return ids


@dataclass
class ToolRuntimeResult:
    generated_token_ids: list[int]
    text: str
    injections: list[dict] = field(default_factory=list)
    ended: bool = False
    model_steps: int = 0
    spans: int = 0
    constraint_fallbacks: int = 0
    front_end_call: str | None = None
    tail_text: str = ""  # what the model said outside calls and injected results (greeting, explanation)


THINK_HARDER_PRE_HOOK: Any = None
THINK_HARDER_HOOK: Any = None
THINK_HARDER_TAIL_HOOK: Any = None

try:
    from reference.stage3_think_harder import (
        think_harder_adjust_tail as _DEF_TAIL_HOOK,
    )
    from reference.stage3_think_harder import (
        think_harder_pre_decision as _DEF_PRE_HOOK,
    )
    from reference.stage3_think_harder import (
        think_harder_select_call as _DEF_CALL_HOOK,
    )
except ImportError:
    _DEF_PRE_HOOK = _DEF_CALL_HOOK = _DEF_TAIL_HOOK = None


def generate_tool_reply(
    model: IntegerModel,
    prompt_token_ids: Sequence[int],
    tokenizer,
    pieces: Sequence[str],
    *,
    previous_result: ToolResult | None = None,
    front_end_call: str | None = None,
    max_new_tokens: int = REPLY_TOKEN_CAP,
    max_context_tokens: int = CONTEXT_TOKEN_CAP,
    constrained: bool = True,
    think_harder: bool = False,
) -> ToolRuntimeResult:
    """Greedy reply with tool-span constraint and result injection. See the module docstring for the exact steps."""
    if not 0 <= max_new_tokens <= REPLY_TOKEN_CAP:
        raise ValueError("max_new_tokens must be between 0 and the 45-token reply cap")
    prompt = [int(v) for v in prompt_token_ids]
    if not prompt:
        raise ValueError("prompt_token_ids must not be empty")
    generated: list[int] = []
    out = ToolRuntimeResult(generated, "")
    last = previous_result
    prompt_text_cache: str | None = None

    def get_prompt_text() -> str:
        nonlocal prompt_text_cache
        if prompt_text_cache is None:
            prompt_text_cache = tokenizer.decode(prompt)
        return prompt_text_cache

    def inject(call_text: str, tokens_before: int) -> None:
        nonlocal last
        result = run_tool_span(call_text, last)
        last = result
        ids = [int(v) for v in tokenizer.encode(result.injected_text, out_type=int)]
        room = max(0, max_new_tokens - len(generated))
        generated.extend(ids[:room])
        out.injections.append({"call": call_text, "result_text": result.injected_text, "tag": getattr(result, "tag", None),
                               "approx": bool(result.approx), "after_generated_token_index": tokens_before,
                               "truncated_to_reply_cap": len(ids) > room})

    if front_end_call:
        ids = [int(v) for v in tokenizer.encode(f"<calc>{front_end_call}</calc>", out_type=int)]
        if len(ids) <= max_new_tokens:
            generated.extend(ids)
            out.front_end_call = front_end_call
            out.spans += 1
            inject(front_end_call, len(generated) - 1)

    in_calc = False
    constraint: ToolSpanConstraint | None = None
    calc_tokens: list[int] = []
    calc_open_gen_idx: int = 0
    tail_ids: list[int] = []
    while len(generated) < max_new_tokens and not out.ended:
        context = (prompt + generated)[-max_context_tokens:]
        logits = np.asarray(model.forward(context))
        if logits.ndim != 1 or logits.size == 0 or not np.issubdtype(logits.dtype, np.integer):
            raise TypeError("integer model must return a non-empty integer logit vector")
        out.model_steps += 1
        token_id = int(np.argmax(logits))
        active_pre = THINK_HARDER_PRE_HOOK if THINK_HARDER_PRE_HOOK is not None else _DEF_PRE_HOOK
        if think_harder and not generated and active_pre is not None:
            override_tok = active_pre(get_prompt_text(), last, token_id, logits)
            if isinstance(override_tok, str):
                # A scope refusal is a complete reply; do not let the model
                # continue it into an unrelated tool call. Reserve the end token.
                refusal_ids = [int(v) for v in tokenizer.encode(override_tok, out_type=int)]
                tail_ids = refusal_ids[:max_new_tokens - 1]
                generated.extend(tail_ids + [END_TOKEN_ID])
                out.ended = True
                break
            elif override_tok is not None:
                token_id = int(override_tok)
        if in_calc and constraint is not None:
            if constraint.allowed_token_ids():
                token_id = constraint.select_token(logits)
                constraint.advance(token_id)
            else:
                out.constraint_fallbacks += 1
                constraint = None
        elif not in_calc and constrained and out.injections and tail_ids:
            tail_so_far = "".join(piece_text(pieces[t]) for t in tail_ids if 0 <= t < len(pieces))
            m_tail = _TAIL_PREFIX_RE.search(tail_so_far)
            if m_tail is not None:
                prefix = m_tail.group(1)
                raw_vals = _RESULT_VAL_RE.findall(out.injections[-1]["result_text"])
                inj_vals = list(dict.fromkeys([*raw_vals, *(v.lstrip("-") for v in raw_vals)]))
                targets = [v for v in inj_vals if len(v) > len(prefix) and v.startswith(prefix) and v not in tail_so_far]
                if targets:
                    scale = 250.0 if hasattr(logits, "dtype") and str(logits.dtype).startswith(("int", "uint")) else 2.0
                    bonus = EXTENSION_BONUS * scale
                    best_score = (float(logits[token_id]), -token_id)
                    for tid in range(10, min(len(pieces), logits.size)):
                        pt = piece_text(pieces[tid])
                        if pt and all(c.isdigit() or c in "./" for c in pt) and any(v.startswith(prefix + pt) for v in targets):
                            cand_score = (float(logits[tid]) + bonus, -tid)
                            if cand_score > best_score:
                                best_score = cand_score
                                token_id = tid
        generated.append(token_id)
        if token_id not in (END_TOKEN_ID, CALC_OPEN_ID, CALC_CLOSE_ID) and not in_calc:
            tail_ids.append(token_id)
        if token_id == END_TOKEN_ID:
            out.ended = True
        elif token_id == CALC_OPEN_ID:
            in_calc, calc_tokens = True, []
            calc_open_gen_idx = len(generated) - 1
            out.spans += 1
            constraint = ToolSpanConstraint(tokenizer.decode(prompt + generated), pieces) if constrained else None
        elif token_id == CALC_CLOSE_ID and in_calc:
            in_calc = False
            call_text = (constraint.text if constraint is not None else tokenizer.decode(calc_tokens)).strip()
            constraint = None
            active_call = THINK_HARDER_HOOK if THINK_HARDER_HOOK is not None else _DEF_CALL_HOOK
            if think_harder and active_call is not None:
                best_call = active_call(
                    get_prompt_text(),
                    call_text,
                    last,
                    model,
                    (prompt + generated[: calc_open_gen_idx + 1])[-max_context_tokens:],
                    tokenizer,
                    pieces,
                )
                if best_call and best_call != call_text:
                    call_text = best_call
                    new_span_ids = [int(v) for v in tokenizer.encode(f"<calc>{call_text}</calc>", out_type=int)]
                    if calc_open_gen_idx + len(new_span_ids) <= max_new_tokens:
                        generated[calc_open_gen_idx:] = new_span_ids
            inject(call_text, len(generated) - 1)
        elif in_calc:
            calc_tokens.append(token_id)

    active_tail = THINK_HARDER_TAIL_HOOK if THINK_HARDER_TAIL_HOOK is not None else _DEF_TAIL_HOOK
    if think_harder and out.injections and active_tail is not None:
        cur_tail = tokenizer.decode(tail_ids) if tail_ids else ""
        new_tail_info = active_tail(
            get_prompt_text(),
            out.injections[-1]["call"],
            out.injections[-1]["result_text"],
            cur_tail,
            out.ended,
            tokenizer,
        )
        if new_tail_info is not None:
            new_tail_text, force_end = new_tail_info
            new_tail_ids = [int(v) for v in tokenizer.encode(" " + new_tail_text.lstrip(), out_type=int)]
            prefix_len = out.injections[-1]["after_generated_token_index"] + 1
            inj_ids = [int(v) for v in tokenizer.encode(out.injections[-1]["result_text"], out_type=int)]
            base_idx = min(len(generated), prefix_len + len(inj_ids))
            room = max_new_tokens - base_idx - (1 if force_end else 0)
            if room > 0:
                generated[base_idx:] = new_tail_ids[:room] + ([END_TOKEN_ID] if force_end else [])
                tail_ids = new_tail_ids[:room]
                if force_end:
                    out.ended = True

    ids = [t for t in generated if t != END_TOKEN_ID]
    out.text = tokenizer.decode(ids).strip()
    out.tail_text = tokenizer.decode(tail_ids).strip() if tail_ids else ""
    return out


def front_end_call_for(user_text: str) -> str | None:
    """The call the typed-math detector would make for this prompt, or None."""
    found = detect_typed_math(user_text)
    return typed_call(found) if found else None
