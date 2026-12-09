"""Runtime tests use only synthetic prompts, logits, and tokenizer fixtures."""
from typing import ClassVar

import numpy as np

from reference.stage3_chat_runtime import (
    SHIPPED_CALC_CONSTRAINT_MODE,
    SHIPPED_KEEP_RESULT_LEADING_SPACE,
    generate_chat_reply,
)

# These tests script arbitrary fixture tokens, so they switch the <calc> constraint off. The shipped defaults are
# covered by tests/test_stage3_calc_constraint.py and by the golden files.
UNCONSTRAINED = {"calc_constraint_mode": None}


class FixtureTokenizer:
    pieces: ClassVar[dict[int, str]] = {10: "2", 11: " ", 12: "+", 13: " ", 14: "3"}

    def decode(self, token_ids):
        return "".join(self.pieces.get(int(token), "") for token in token_ids)

    def encode(self, text, out_type=int):
        assert text == "5"
        return [929, 15]


class ScriptedModel:
    def __init__(self, selected):
        self.selected = list(selected)
        self.contexts = []

    def forward(self, token_ids):
        self.contexts.append(list(token_ids))
        logits = np.zeros(1024, dtype=np.int32)
        chosen = self.selected[min(len(self.contexts) - 1, len(self.selected) - 1)]
        logits[chosen] = 10
        return logits


def test_shipped_defaults_are_the_e048_decision():
    assert SHIPPED_CALC_CONSTRAINT_MODE == "numbers"
    assert SHIPPED_KEEP_RESULT_LEADING_SPACE is True


def test_runtime_injects_calc_result_with_its_leading_929_by_default():
    model = ScriptedModel([6, 10, 11, 12, 13, 14, 7, 5])
    result = generate_chat_reply(model, [8, 20], FixtureTokenizer(), **UNCONSTRAINED)
    assert result.generated_token_ids == [6, 10, 11, 12, 13, 14, 7, 929, 15, 5]
    assert result.injections[0]["dropped_leading_token_929"] is False
    assert result.injections[0]["injected_token_ids"] == [929, 15]
    assert len(result.model_step_logit_hashes) == 8  # injected tokens have no model step


def test_runtime_can_still_drop_only_the_leading_929():
    model = ScriptedModel([6, 10, 11, 12, 13, 14, 7, 5])
    result = generate_chat_reply(model, [8, 20], FixtureTokenizer(), keep_result_leading_space=False, **UNCONSTRAINED)

    assert result.generated_token_ids == [6, 10, 11, 12, 13, 14, 7, 15, 5]
    assert result.ended is True
    assert len(result.model_step_logit_hashes) == 8  # injected token 15 has no model step
    injection = result.injections[0]
    assert injection["expression"] == "2 + 3"
    assert injection["result_text"] == "5"
    assert injection["encoded_result_token_ids"] == [929, 15]
    assert injection["dropped_leading_token_929"] is True
    assert injection["injected_token_ids"] == [15]
    hashes = [row["logit_sha256_i64le"] for row in result.model_step_logit_hashes]
    assert len(set(hashes)) == 8
    assert all(len(value) == 64 for value in hashes)


def test_runtime_caps_reply_and_context_and_uses_lowest_id_on_logit_tie():
    class TiedModel:
        def __init__(self):
            self.contexts = []

        def forward(self, token_ids):
            self.contexts.append(list(token_ids))
            logits = np.zeros(1024, dtype=np.int32)
            logits[21] = logits[20] = 7
            return logits

    model = TiedModel()
    result = generate_chat_reply(model, list(range(128)), FixtureTokenizer(), max_new_tokens=45, **UNCONSTRAINED)
    assert result.generated_token_ids == [20] * 45
    assert len(result.model_step_logit_hashes) == 45
    assert all(len(context) == 128 for context in model.contexts)


def test_calc_result_injection_respects_remaining_reply_budget():
    model = ScriptedModel([6, 10, 11, 12, 13, 14, 7])
    result = generate_chat_reply(model, [8], FixtureTokenizer(), max_new_tokens=8, **UNCONSTRAINED)
    # Seven model tokens through </calc> leave one slot; result encoding [929, 15]
    # emits only its leading 929 and reports the truncation.
    assert result.generated_token_ids == [6, 10, 11, 12, 13, 14, 7, 929]
    assert result.injections[0]["truncated_to_reply_cap"] is True
