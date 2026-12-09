"""FIXTRAIN: R32 loss-mask visualizer and R33 train/runtime tokenization parity, behavioural tests. [host]

Written test-first against the 2026-11-13 truth-pass gaps: the 929-inside-span bug, missing trainer-path view,
missing weighted-loss reconstruction, missing tokenizer version/fingerprint/mismatch blocking, and no
classification of unexpected 929 differences. CPU only, synthetic fixtures plus the real tok_v1 model
(skipped with a reason when absent). No evaluation, probe or protected split file is opened.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pytest
import torch

from tools.ffn_observatory.research import loss_mask_view as view
from tools.ffn_observatory.research import tokenization_parity as parity
from train.stage3_dataset import (
    EncodedChatExample,
    encode_conversation_with_bot_and_calc_mask,
    masked_cross_entropy_loss,
    sample_chat_batch,
)

PAD = 2
END = 5
LEADING_SPACE = 929
REAL_TOKENIZER_PATH = Path("/Users/ishaandixit/TIG1/datasets/stage3_tok_v1/tok_v1.model")
REAL_TOKENIZER_SHA256 = "8e0a3190ee0d3cb9fa070faf888083c3dda865b291d2d30031fe6d85b60c7485"


class _FakeProcessor:
    """Digit results get a leading 929 (as SentencePiece does); other text maps to 1000+ord."""

    def __init__(self, model_bytes: bytes = b"model-A") -> None:
        self._model_bytes = model_bytes

    def encode(self, text: str, out_type: type = int) -> list[int]:
        if text and text.isdigit():
            return [LEADING_SPACE] + [100 + int(char) for char in text]
        return [1000 + ord(char) for char in text]

    def decode(self, token_ids: list[int]) -> str:
        return " ".join(str(token_id) for token_id in token_ids)

    def serialized_model_proto(self) -> bytes:
        return self._model_bytes


def _example(token_ids: list[int], loss_mask: list[float]) -> EncodedChatExample:
    return EncodedChatExample(
        token_ids=tuple(token_ids),
        loss_mask=tuple(loss_mask),
        style="normal",
        category="arith",
        raw_conversation={},
    )


# ------------------------------------------------------------------ R32: 929 inside injected spans


def test_leader_reproduction_929_inside_injected_span_is_flagged() -> None:
    violations = view.check_loss_mask([7, 5, 929, 6, 2], [0, 0, 0, 0, 0], [(1, 4)])

    assert violations == [{"index": 2, "kind": "leading_space_token_in_injected_result", "token_id": 929}]


def test_every_929_inside_any_of_several_spans_is_flagged_and_outside_ones_are_not() -> None:
    token_ids = [929, 1, 4, 929, 929, 9, 929]  # indices 0,3,4 are inside spans; 2 and 6 are outside
    spans = [(0, 2), (3, 6)]

    violations = view.check_loss_mask(token_ids, [0.0] * 7, spans)

    assert [violation["index"] for violation in violations] == [0, 3, 4]
    assert all(violation["kind"] == "leading_space_token_in_injected_result" for violation in violations)


def test_929_outside_every_injected_span_is_not_a_violation() -> None:
    assert view.check_loss_mask([929, 10, 929], [1.0, 1.0, 1.0], []) == []


def test_injected_span_without_929_has_no_violation_even_with_zero_mask() -> None:
    assert view.check_loss_mask([10, 12, 13, 11], [1.0, 0.0, 0.0, 1.0], [(1, 3)]) == []


# ------------------------------------------------------------------ R32: trainer-path view and loss


def test_zero_weight_label_and_ignored_position_are_distinct_states() -> None:
    # One example of length 4 (t_len = 3), seq_len 6: positions 3..5 are ignored padding, not zero-weight labels.
    rows = view.build_training_view_rows([10, 11, 12, 5], [0.0, 1.0, 0.0, 1.0], [], seq_len=6)

    assert [row["ignored"] for row in rows] == [False, False, False, True, True, True]
    assert rows[1]["target_token_id"] == 12 and rows[1]["loss_weight"] == 0.0
    assert rows[1]["zero_weight_label"] is True and rows[1]["ignored"] is False
    assert rows[3]["ignored"] is True and rows[3]["zero_weight_label"] is False
    assert rows[3]["target_token_id"] == PAD and rows[3]["loss_weight"] == 0.0


def test_missing_loss_weight_is_refused_not_silently_treated_as_zero() -> None:
    with pytest.raises(TypeError, match="numeric"):
        view.build_training_view_rows([10, 11, 12], [1.0, None, 1.0], [], seq_len=4)


def test_training_view_matches_real_sample_chat_batch_for_truncated_and_full_lengths() -> None:
    example = _example([10, 11, 12, 13, END, 14], [0.0, 1.0, 1.0, 0.0, 1.0, 1.0])

    for seq_len in (3, 8):
        rng = np.random.default_rng(0)
        inputs, targets, masks = sample_chat_batch([example], batch_size=1, seq_len=seq_len, rng=rng, device="cpu")
        rows = view.build_training_view_rows(list(example.token_ids), list(example.loss_mask), [], seq_len=seq_len)

        assert [row["input_token_id"] for row in rows] == inputs[0].tolist()
        assert [row["target_token_id"] for row in rows] == targets[0].tolist()
        assert [row["loss_weight"] for row in rows] == pytest.approx(masks[0].tolist())


def test_weighted_loss_reconstruction_matches_hand_computed_toy_values() -> None:
    # (2*1 + 4*1) / (1 + 1) = 3.0 ; the zero-weight position contributes nothing to numerator or denominator.
    assert view.reconstruct_weighted_loss([2.0, 1.0, 4.0], [1.0, 0.0, 1.0]) == pytest.approx(3.0)


def test_all_zero_weights_give_zero_loss_like_the_trainer_clamp_not_nan() -> None:
    assert view.reconstruct_weighted_loss([2.0, 9.0], [0.0, 0.0]) == 0.0


def test_weighted_loss_reconstruction_matches_trainer_masked_cross_entropy() -> None:
    rng = np.random.default_rng(12345)
    logits = rng.normal(size=(1, 3, 4)).astype(np.float64)
    targets = np.array([[2, 0, 3]], dtype=np.int64)
    weights = np.array([[1.0, 0.0, 1.0]], dtype=np.float32)

    # Independent brute-force negative log-likelihood per position (no torch, no library softmax).
    brute_force_nll = []
    for position in range(3):
        scores = logits[0, position]
        log_normaliser = np.log(sum(np.exp(score) for score in scores))
        brute_force_nll.append(-(scores[targets[0, position]] - log_normaliser))
    expected = (brute_force_nll[0] * 1.0 + brute_force_nll[2] * 1.0) / 2.0

    trainer_value = masked_cross_entropy_loss(
        torch.tensor(logits, dtype=torch.float32),
        torch.tensor(targets),
        torch.tensor(weights),
    ).item()
    reconstructed = view.reconstruct_weighted_loss(brute_force_nll, weights[0].tolist())

    assert reconstructed == pytest.approx(expected, rel=1e-9)
    assert trainer_value == pytest.approx(expected, rel=1e-5)


def test_packing_is_absent_each_row_holds_exactly_one_example() -> None:
    first = _example([10, 11, 12, END], [0.0, 1.0, 1.0, 1.0])
    second = _example([20, 21, END], [0.0, 1.0, 1.0])
    rng = np.random.default_rng(3)

    inputs, _targets, _masks = sample_chat_batch([first, second], batch_size=16, seq_len=8, rng=rng, device="cpu")

    for row in inputs.tolist():
        content = [token for token in row if token != PAD]
        assert content in ([10, 11, 12], [20, 21]), f"row mixes or concatenates examples: {row}"


def test_real_encoder_end_token_is_a_trainable_target_with_weight_one() -> None:
    if not REAL_TOKENIZER_PATH.exists():
        pytest.skip(f"real tokenizer absent: {REAL_TOKENIZER_PATH}")
    import sentencepiece as spm

    processor = spm.SentencePieceProcessor(model_file=str(REAL_TOKENIZER_PATH))
    conversation = {
        "style": "normal",
        "category": "arith",
        "turns": [{"role": "user", "text": "what is 3+4"}, {"role": "bot", "text": "<calc>3+4</calc>7 done"}],
    }
    encoded = encode_conversation_with_bot_and_calc_mask(conversation, processor)
    rows = view.build_training_view_rows(list(encoded.token_ids), list(encoded.loss_mask), [], seq_len=len(encoded.token_ids))

    last_real = [row for row in rows if not row["ignored"]][-1]
    assert last_real["target_token_id"] == END
    assert last_real["target_is_end_token"] is True and last_real["loss_weight"] == 1.0


# ------------------------------------------------------------------ R33: tokenizer version, fingerprint, blocking


def test_real_tokenizer_expression_fixture_differs_only_by_intentional_leading_space_929() -> None:
    if not REAL_TOKENIZER_PATH.exists():
        pytest.skip(f"real tokenizer absent: {REAL_TOKENIZER_PATH}")
    import sentencepiece as spm

    processor = spm.SentencePieceProcessor(model_file=str(REAL_TOKENIZER_PATH))
    conversation = {
        "style": "normal",
        "category": "arith",
        "turns": [
            {"role": "user", "text": "what is 3+4 and 1+1"},
            {"role": "bot", "text": "<calc>3+4</calc>7 then <calc>1+1</calc>2"},
        ],
    }

    report = parity.compare_conversation_encodings(conversation, processor)

    assert report["tokenizer_fingerprint_sha256"] == REAL_TOKENIZER_SHA256
    assert report["unexpected_929_count"] == 0
    assert report["unexplained_difference_count"] == 0
    assert len(report["classified_differences"]) == 2  # one inserted 929 per injected result digit run
    assert all(row["status"] == "only_training" and row["training_token_id"] == LEADING_SPACE for row in report["classified_differences"])
    assert all(row["is_intentional"] is True for row in report["classified_differences"])
    # Independent check: deleting exactly those two 929 positions from the training stream gives the runtime stream.
    removed = {row["training_index"] for row in report["classified_differences"]}
    training_without_inserted = [token for index, token in enumerate(report["training_token_ids"]) if index not in removed]
    assert training_without_inserted == report["runtime_token_ids"]


def test_tokenizer_fingerprint_is_sha256_of_serialized_model_bytes() -> None:
    fake = _FakeProcessor(model_bytes=b"model-A")

    assert parity.tokenizer_fingerprint_sha256(fake) == hashlib.sha256(b"model-A").hexdigest()


def test_tokenizer_mismatch_refuses_the_comparison() -> None:
    training = _FakeProcessor(model_bytes=b"model-A")
    other_runtime = _FakeProcessor(model_bytes=b"model-B")
    conversation = {"style": "normal", "turns": [{"role": "user", "text": "q"}, {"role": "bot", "text": "<calc>1</calc>1"}]}

    with pytest.raises(parity.TokenizerMismatchError, match="fingerprint"):
        parity.compare_conversation_encodings(conversation, training, runtime_processor=other_runtime)
    with pytest.raises(parity.TokenizerMismatchError):
        parity.compare_conversation_encodings(conversation, training, expected_tokenizer_sha256="0" * 64)


def test_no_pin_given_means_no_mismatch_check_and_the_fingerprint_is_still_reported() -> None:
    conversation = {"style": "normal", "turns": [{"role": "user", "text": "q"}, {"role": "bot", "text": "<calc>1</calc>1"}]}
    fake = _FakeProcessor(model_bytes=b"model-A")

    report = parity.compare_conversation_encodings(conversation, fake)

    assert report["tokenizer_fingerprint_sha256"] == hashlib.sha256(b"model-A").hexdigest()
    assert report["parity_rule_version"] == parity.PARITY_RULE_VERSION


def test_unexpected_929_insertion_on_the_training_side_is_flagged() -> None:
    training = [1, LEADING_SPACE, 2, 3]
    runtime_records = [
        {"token_id": 1, "source": "bot_text"},
        {"token_id": 2, "source": "bot_text"},
        {"token_id": 3, "source": "bot_text"},
    ]

    rows = parity.classify_differences(training, runtime_records, training_loss_mask=[1.0, 1.0, 1.0, 1.0])

    assert len(rows) == 1
    assert rows[0]["classification"] == "unexpected_929"
    assert rows[0]["is_intentional"] is False


def test_unexpected_929_removal_on_the_runtime_side_is_flagged() -> None:
    training = [1, 2, 3]
    runtime_records = [{"token_id": 1, "source": "bot_text"}, {"token_id": LEADING_SPACE, "source": "bot_text"},
                       {"token_id": 2, "source": "bot_text"}, {"token_id": 3, "source": "bot_text"}]

    rows = parity.classify_differences(training, runtime_records)

    assert [(row["status"], row["classification"]) for row in rows] == [("only_runtime", "unexpected_929")]


def test_929_before_a_calc_result_is_named_intentional_under_the_rule_version() -> None:
    training = [1, LEADING_SPACE, 7, 2]
    runtime_records = [
        {"token_id": 1, "source": "bot_text"},
        {"token_id": 7, "source": "calc_result"},
        {"token_id": 2, "source": "end"},
    ]

    rows = parity.classify_differences(training, runtime_records, training_loss_mask=[1.0, 0.0, 0.0, 1.0])

    assert len(rows) == 1
    assert rows[0]["classification"] == f"{parity.PARITY_RULE_VERSION}:leading_space_929_before_calc_result"
    assert rows[0]["is_intentional"] is True
    assert rows[0]["training_loss_weight"] == pytest.approx(0.0)  # provenance: the 929 itself carries loss 0 here


def test_non_929_difference_is_unexplained_not_silently_accepted() -> None:
    rows = parity.classify_differences([1, 2, 3], [{"token_id": 1, "source": "bot_text"},
                                                   {"token_id": 9, "source": "bot_text"},
                                                   {"token_id": 3, "source": "bot_text"}])

    assert [row["classification"] for row in rows] == ["unexplained_difference"]


def test_runtime_records_carry_source_provenance_for_calc_result_digits() -> None:
    conversation = {"style": "normal", "turns": [{"role": "user", "text": "q"}, {"role": "bot", "text": "<calc>1+1</calc>2 ok"}]}

    records = parity.runtime_style_token_records(conversation, _FakeProcessor())
    sources = [record["source"] for record in records]

    assert "calc_result" in sources and "calc_expression" in sources
    result_tokens = [record["token_id"] for record in records if record["source"] == "calc_result"]
    assert result_tokens == [102]  # fake encode("2") = [929, 102]; the runtime strips the leading 929 only


def test_processor_without_serialized_model_has_unknown_fingerprint_and_cannot_be_pinned() -> None:
    class _StubWithoutModel:
        def encode(self, text: str, out_type: type = int) -> list[int]:
            return [ord(char) for char in text]

    conversation = {"style": "normal", "turns": [{"role": "user", "text": "q"}, {"role": "bot", "text": "<calc>1</calc>1"}]}

    report = parity.compare_conversation_encodings(conversation, _StubWithoutModel())

    assert report["tokenizer_fingerprint_sha256"] is None
    with pytest.raises(parity.TokenizerMismatchError, match="cannot verify"):
        parity.compare_conversation_encodings(conversation, _StubWithoutModel(), expected_tokenizer_sha256="0" * 64)
