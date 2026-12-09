"""Greedy Stage 3 chat runtime with integer ``<calc>`` result injection."""
from __future__ import annotations

import hashlib
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Protocol

import numpy as np

from reference.fnv1a_32 import fnv1a_32
from reference.stage3_calc_constraint import CalcExpressionConstraint, collect_context_numbers
from reference.stage3_calc_evaluator import evaluate_expression_or_error

END_TOKEN_ID = 5
CALC_OPEN_ID = 6
CALC_CLOSE_ID = 7
LEADING_SPACE_TOKEN_ID = 929
REPLY_TOKEN_CAP = 45
CONTEXT_TOKEN_CAP = 128
# Shipped decode mode, chosen on the 133-row selection split in experiments/E048_deployed_decode_mode:
# the operand constraint took the integer model from 77 to 107 correct expressions [host-int], and keeping the
# result's leading token 929 (the training sequence) took repeated-</calc> replies from 9 to 0 [host-int].
SHIPPED_CALC_CONSTRAINT_MODE = "numbers"
SHIPPED_KEEP_RESULT_LEADING_SPACE = True


class IntegerModel(Protocol):
    def forward(self, token_ids: Sequence[int]) -> np.ndarray: ...


class Tokenizer(Protocol):
    def encode(self, text: str, out_type: type = int) -> Sequence[int]: ...
    def decode(self, token_ids: Sequence[int]) -> str: ...


@dataclass
class Stage3RuntimeResult:
    generated_token_ids: list[int]
    model_step_logit_hashes: list[dict]
    injections: list[dict]
    ended: bool

    def to_dict(self) -> dict:
        return asdict(self)


def _logit_sha256(logits: Sequence[int] | np.ndarray) -> str:
    values = np.asarray(logits)
    if values.ndim != 1 or not np.issubdtype(values.dtype, np.integer):
        raise TypeError("integer model logits must be a one-dimensional integer vector")
    # Canonical signed little-endian int64 encoding independent of host platform.
    payload = np.asarray(values, dtype="<i8").tobytes(order="C")
    return hashlib.sha256(payload).hexdigest()


def encode_prompt_segments(tokenizer: Tokenizer, segments: Sequence[str]) -> list[int]:
    """Encode each segment on its own and concatenate, exactly as the training encoder does.

    `train/stage3_dataset.py` encodes the style token, each `<user>TEXT`, each `<bot>`, each stretch of bot
    text, each `<calc>EXPR</calc>`, each injected result and each `<end>` as separate segments. SentencePiece
    starts every segment with token 929, so a prompt encoded as one string is NOT what the model was trained on.
    """
    token_ids: list[int] = []
    for segment in segments:
        if not segment:
            raise ValueError("prompt segments must not be empty")
        token_ids.extend(int(value) for value in tokenizer.encode(segment, out_type=int))
    return token_ids


def generate_chat_reply(
    model: IntegerModel,
    prompt_token_ids: Sequence[int],
    tokenizer: Tokenizer,
    *,
    max_new_tokens: int = REPLY_TOKEN_CAP,
    max_context_tokens: int = CONTEXT_TOKEN_CAP,
    calc_constraint_mode: str | None = SHIPPED_CALC_CONSTRAINT_MODE,
    keep_result_leading_space: bool = SHIPPED_KEEP_RESULT_LEADING_SPACE,
) -> Stage3RuntimeResult:
    """Generate up to 45 reply tokens; injected calc digits consume the same cap.

    ``prompt_token_ids`` should include the selected style token and end at the
    assistant's ``<bot>`` marker. Model-step hashes cover only actual model
    calls, never calculator-injected result tokens.

    ``calc_constraint_mode`` (``None``, ``"numbers"``, ``"grammar"``, ``"grammar_once"``): inside a ``<calc>``
    span, choose the highest-logit token among those `CalcExpressionConstraint` allows (lowest ID on a tie).
    Allowed numbers are the digit runs in the context at the moment ``<calc>`` is written, plus unit constants.
    ``keep_result_leading_space`` injects the standalone encoding of the result, including its leading token
    929, which is the sequence the training encoder produces after ``</calc>``.
    """
    if not 0 <= max_new_tokens <= REPLY_TOKEN_CAP:
        raise ValueError("max_new_tokens must be between 0 and the 45-token reply cap")
    if not 1 <= max_context_tokens <= CONTEXT_TOKEN_CAP:
        raise ValueError("max_context_tokens must be between 1 and 128")
    prompt = [int(value) for value in prompt_token_ids]
    if not prompt:
        raise ValueError("prompt_token_ids must not be empty")

    generated: list[int] = []
    steps: list[dict] = []
    injections: list[dict] = []
    in_calc = False
    calc_tokens: list[int] = []
    constraint: CalcExpressionConstraint | None = None
    ended = False

    while len(generated) < max_new_tokens:
        context = (prompt + generated)[-max_context_tokens:]
        logits = np.asarray(model.forward(context))
        if logits.ndim != 1 or logits.size == 0 or not np.issubdtype(logits.dtype, np.integer):
            raise TypeError("integer model must return a non-empty integer logit vector")
        token_id = int(np.argmax(logits))  # first maximum is the lowest token id
        constrained_candidates = None
        if in_calc and constraint is not None:
            candidates = constraint.allowed_token_ids()  # ascending IDs, so the first maximum is the lowest ID
            constrained_candidates = len(candidates)
            if candidates:
                token_id = max(candidates, key=lambda candidate: int(logits[candidate]))
                constraint.advance(token_id)
            else:
                constraint = None  # no legal continuation: finish this span unconstrained and record it
        steps.append({
            "step": len(steps),
            "context_tokens": len(context),
            "logit_sha256_i64le": _logit_sha256(logits),
            "logit_fnv1a32_i32le": fnv1a_32(np.asarray(logits, dtype="<i4").tobytes()),
            "selected_token_id": token_id,
        })
        if constrained_candidates is not None:
            steps[-1]["constrained_candidate_count"] = constrained_candidates
        generated.append(token_id)

        if token_id == END_TOKEN_ID:
            ended = True
            break
        if token_id == CALC_OPEN_ID:
            in_calc = True
            calc_tokens = []
            if calc_constraint_mode is not None:
                constraint = CalcExpressionConstraint(
                    collect_context_numbers(prompt + generated), calc_constraint_mode
                )
        elif token_id == CALC_CLOSE_ID and in_calc:
            in_calc = False
            constraint = None
            expression = tokenizer.decode(calc_tokens)
            result_text = evaluate_expression_or_error(expression)
            result_ids = [int(value) for value in tokenizer.encode(result_text, out_type=int)]
            dropped_leading_space = bool(result_ids and result_ids[0] == LEADING_SPACE_TOKEN_ID)
            if keep_result_leading_space:
                dropped_leading_space = False
            elif dropped_leading_space:
                result_ids = result_ids[1:]
            available = max_new_tokens - len(generated)
            emitted = result_ids[:available]
            generated.extend(emitted)
            injections.append({
                "after_generated_token_index": len(generated) - len(emitted) - 1,
                "expression": expression,
                "result_text": result_text,
                "encoded_result_token_ids": [int(v) for v in tokenizer.encode(result_text, out_type=int)],
                "dropped_leading_token_929": dropped_leading_space,
                "injected_token_ids": emitted,
                "truncated_to_reply_cap": len(emitted) < len(result_ids),
            })
        elif in_calc:
            calc_tokens.append(token_id)

    return Stage3RuntimeResult(generated, steps, injections, ended)
