"""E040 training-diagnostic tools: acceptance tests (written before the implementation). [host]

Covers O32 (loss-mask view), O33 (train/runtime tokenization parity), O40 (noise floor), F80 (INT8 clamp
tracker), F118 (per-row history ledger) and F119 (flip-flop row flagger). CPU only, synthetic fixtures only.
No evaluation file is opened or read.
"""

from __future__ import annotations

import json
import random

import numpy as np
import pytest

from tools.ffn_observatory.research import clamp_tracker, flip_flop, loss_mask_view, noise_floor, row_history
from tools.ffn_observatory.research import tokenization_parity as parity
from train.stage3_dataset import encode_conversation_with_bot_and_calc_mask

PAD_TOKEN_ID = 2
LEADING_SPACE_TOKEN_ID = 929


# ---------------------------------------------------------------- O32 loss-mask visualizer


def test_o32_injected_result_digits_are_reported_as_masked_and_not_trainable() -> None:
    # 10,11 are bot text (loss); 12,13 are an injected <calc> result (mask 0); 14,15 bot text (loss); 2,2 padding.
    token_ids = [10, 11, 12, 13, 14, 15, PAD_TOKEN_ID, PAD_TOKEN_ID]
    loss_mask = [1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0]

    rows = loss_mask_view.view_loss_mask(
        token_ids, loss_mask, injected_result_spans=[(2, 4)], pad_token_id=PAD_TOKEN_ID
    )

    assert [row["role"] for row in rows] == [
        "trainable_bot",
        "trainable_bot",
        "injected_result",
        "injected_result",
        "trainable_bot",
        "trainable_bot",
        "padding",
        "padding",
    ]
    assert [row["gets_loss"] for row in rows] == [True, True, False, False, True, True, False, False]
    assert (
        loss_mask_view.check_loss_mask(token_ids, loss_mask, injected_result_spans=[(2, 4)], pad_token_id=PAD_TOKEN_ID)
        == []
    )


def test_o32_injected_result_with_nonzero_mask_is_a_violation() -> None:
    token_ids = [10, 12, 13, 11]
    loss_mask = [1.0, 1.0, 1.0, 1.0]  # result digits 12,13 wrongly trainable

    violations = loss_mask_view.check_loss_mask(token_ids, loss_mask, injected_result_spans=[(1, 3)])

    assert {violation["index"] for violation in violations} == {1, 2}
    assert all(violation["kind"] == "injected_result_has_loss" for violation in violations)


def test_o32_padding_with_loss_is_a_violation_and_clean_padding_is_not() -> None:
    token_ids = [10, 11, PAD_TOKEN_ID, PAD_TOKEN_ID]
    clean = [1.0, 1.0, 0.0, 0.0]
    dirty = [1.0, 1.0, 1.0, 0.0]

    assert loss_mask_view.check_loss_mask(token_ids, clean, pad_token_id=PAD_TOKEN_ID) == []
    violations = loss_mask_view.check_loss_mask(token_ids, dirty, pad_token_id=PAD_TOKEN_ID)
    assert [(violation["index"], violation["kind"]) for violation in violations] == [(2, "padding_has_loss")]


def test_o32_leading_space_token_929_inside_an_injected_result_is_flagged() -> None:
    token_ids = [10, LEADING_SPACE_TOKEN_ID, 12, 11]
    loss_mask = [1.0, 0.0, 0.0, 1.0]

    violations = loss_mask_view.check_loss_mask(token_ids, loss_mask, injected_result_spans=[(1, 3)])

    assert [(violation["index"], violation["kind"]) for violation in violations] == [
        (1, "leading_space_token_in_injected_result")
    ]


def test_o32_rejects_length_mismatch_and_bad_spans() -> None:
    with pytest.raises(ValueError, match="same length"):
        loss_mask_view.view_loss_mask([1, 2, 3], [1.0, 0.0])
    with pytest.raises(ValueError, match="span"):
        loss_mask_view.view_loss_mask([1, 2, 3], [1.0, 0.0, 1.0], injected_result_spans=[(2, 9)])


# ---------------------------------------------------------------- O33 tokenization parity


class _FakeSentencePieceProcessor:
    """Stand-in for the tok_v1 processor. A standalone digit-only string gets the leading-space token 929
    first (as SentencePiece does for a standalone number), which is the known train/runtime difference."""

    def encode(self, text: str, out_type: type = int) -> list[int]:
        if text and text.isdigit():
            return [LEADING_SPACE_TOKEN_ID] + [100 + int(char) for char in text]
        return [1000 + ord(char) for char in text]

    def decode(self, token_ids: list[int]) -> str:
        return " ".join(str(token_id) for token_id in token_ids)

    def serialized_model_proto(self) -> bytes:
        return b"fake-tok_v1-model"


def _conversation_with_one_calc() -> dict:
    return {
        "style": "normal",
        "category": "arith",
        "turns": [
            {"role": "user", "text": "what is 3+4"},
            {"role": "bot", "text": "<calc>3+4</calc>7 done"},
        ],
    }


def test_o33_training_and_runtime_encodings_differ_only_at_the_injected_result() -> None:
    processor = _FakeSentencePieceProcessor()
    conversation = _conversation_with_one_calc()
    training_ids = list(encode_conversation_with_bot_and_calc_mask(conversation, processor).token_ids)
    runtime_ids = parity.runtime_style_token_ids(conversation, processor)

    differences = parity.compare_token_sequences(training_ids, runtime_ids)

    # Aligned comparison: the only difference is the extra leading-space token 929 that training adds in front of
    # the injected digit. Everything after it is the same token stream, so no shifted-index false positives.
    assert len(differences) == 1
    only_difference = differences[0]
    assert only_difference["status"] == "only_training"
    assert only_difference["training_token_id"] == LEADING_SPACE_TOKEN_ID
    assert only_difference["runtime_token_id"] is None
    rendered = parity.render_side_by_side(training_ids, runtime_ids, processor)
    assert "only_training" in rendered and str(LEADING_SPACE_TOKEN_ID) in rendered


def test_o33_identical_sequences_have_no_differences_and_length_gaps_are_reported() -> None:
    assert parity.compare_token_sequences([1, 2, 3], [1, 2, 3]) == []

    rows = parity.compare_token_sequences([1, 2, 3], [1, 9])

    assert [(row["index"], row["status"]) for row in rows] == [(1, "differs"), (2, "only_training")]


def test_o33_compare_conversation_encodings_reports_the_same_single_difference() -> None:
    processor = _FakeSentencePieceProcessor()

    report = parity.compare_conversation_encodings(_conversation_with_one_calc(), processor)

    assert [(row["status"], row["training_token_id"]) for row in report["differences"]] == [
        ("only_training", LEADING_SPACE_TOKEN_ID)
    ]


def test_o33_runtime_result_encoding_strips_only_a_leading_929() -> None:
    processor = _FakeSentencePieceProcessor()
    assert parity.runtime_result_token_ids("12", processor) == [101, 102]
    assert parity.runtime_result_token_ids("-5", processor) == processor.encode("-5", out_type=int)


# ---------------------------------------------------------------- O40 noise floor


def _row_correctness(number_of_rows: int, number_correct: int) -> list[bool]:
    return [index < number_correct for index in range(number_of_rows)]


def test_o40_known_repeat_and_seed_variance_are_recovered_exactly() -> None:
    # 133 selection rows. Each seed has two adjacent correctness rates, with distinct repeat and seed variance.
    replicates = {
        "seed_a": [_row_correctness(133, 66), _row_correctness(133, 80)],
        "seed_b": [_row_correctness(133, 80), _row_correctness(133, 93)],
        "seed_c": [_row_correctness(133, 93), _row_correctness(133, 106)],
    }

    report = noise_floor.summarize_noise_floor(replicates, bootstrap_resamples=200, bootstrap_seed=7)

    expected_within = np.mean([np.var([66 / 133, 80 / 133], ddof=1), np.var([80 / 133, 93 / 133], ddof=1), np.var([93 / 133, 106 / 133], ddof=1)])
    expected_between = np.var([(66 + 80) / 2 / 133, (80 + 93) / 2 / 133, (93 + 106) / 2 / 133], ddof=1)
    assert report["within_seed_repeat_variance"] == pytest.approx(expected_within)
    assert report["between_seed_variance"] == pytest.approx(expected_between)
    assert report["mean_accuracy"] == pytest.approx((66 + 80 + 80 + 93 + 93 + 106) / 6 / 133)
    assert report["number_of_seeds"] == 3
    assert report["number_of_rows"] == 133
    low, high = report["paired_bootstrap_95_interval"]
    assert low <= report["mean_accuracy"] <= high
    assert report["label"] == "[host]"


def test_o40_bootstrap_of_a_constant_matrix_is_degenerate_and_deterministic() -> None:
    replicates = {"s1": [[True] * 20, [True] * 20], "s2": [[True] * 20, [True] * 20]}

    first = noise_floor.summarize_noise_floor(replicates, bootstrap_resamples=50, bootstrap_seed=3)
    second = noise_floor.summarize_noise_floor(replicates, bootstrap_resamples=50, bootstrap_seed=3)

    assert first["paired_bootstrap_95_interval"] == [1.0, 1.0]
    assert first == second


def test_o40_rejects_inputs_that_cannot_give_both_variances() -> None:
    one_repeat = {"s1": [[True, False]], "s2": [[True, True], [True, False]]}
    one_seed = {"s1": [[True, False], [False, False]]}
    ragged = {"s1": [[True, False], [True]], "s2": [[True, False], [True, False]]}
    with_unscored = {"s1": [[True, None], [True, False]], "s2": [[True, False], [True, False]]}

    with pytest.raises(ValueError, match="at least two repeats"):
        noise_floor.summarize_noise_floor(one_repeat)
    with pytest.raises(ValueError, match="at least two seeds"):
        noise_floor.summarize_noise_floor(one_seed)
    with pytest.raises(ValueError, match="same number of rows"):
        noise_floor.summarize_noise_floor(ragged)
    with pytest.raises(TypeError, match="booleans"):
        noise_floor.summarize_noise_floor(with_unscored)


# ---------------------------------------------------------------- F80 INT8 clamp tracker


def test_f80_boundary_codes_are_endpoint_occupancy_and_not_clipping() -> None:
    codes = np.array([127, -127, 0, 5], dtype=np.int8)
    pre_clamp = np.array([127.0, -127.0, 0.0, 5.0])

    report = clamp_tracker.track_int8_clamp_occupancy(codes, pre_clamp_values=pre_clamp)

    assert report["count_at_plus_127"] == 1
    assert report["count_at_minus_127"] == 1
    assert report["count_at_minus_128"] == 0
    assert report["pre_clamp_available"] is True
    assert report["proven_pre_clamp_overflow_count"] == 0
    assert report["total_codes"] == 4


def test_f80_out_of_range_pre_clamp_values_are_proven_overflow_separate_from_occupancy() -> None:
    codes = np.array([127, -127, 127, 3], dtype=np.int8)  # the clamped codes
    pre_clamp = np.array([130.0, -200.0, 127.0, 3.0])  # 130 and -200 were clipped; 127.0 sits exactly on the edge

    report = clamp_tracker.track_int8_clamp_occupancy(codes, pre_clamp_values=pre_clamp)

    assert report["proven_pre_clamp_overflow_count"] == 2
    assert report["proven_pre_clamp_overflow_positive"] == 1
    assert report["proven_pre_clamp_overflow_negative"] == 1
    assert report["count_at_plus_127"] == 2
    assert report["count_at_minus_127"] == 1


def test_f80_without_pre_clamp_values_overflow_is_reported_as_unproven_not_zero() -> None:
    report = clamp_tracker.track_int8_clamp_occupancy(np.array([-128, 127], dtype=np.int8))

    assert report["pre_clamp_available"] is False
    assert report["proven_pre_clamp_overflow_count"] is None
    assert report["count_at_minus_128"] == 1


def test_f80_rejects_non_int8_codes_and_shape_mismatch() -> None:
    with pytest.raises(ValueError, match="int8"):
        clamp_tracker.track_int8_clamp_occupancy(np.array([1.0, 2.0]))
    with pytest.raises(ValueError, match="int8"):
        clamp_tracker.track_int8_clamp_occupancy(np.array([200], dtype=np.int16))
    with pytest.raises(ValueError, match="shape"):
        clamp_tracker.track_int8_clamp_occupancy(np.array([1, 2], dtype=np.int8), pre_clamp_values=np.array([1.0]))


# ---------------------------------------------------------------- F118 per-row history ledger


def _history_line(row_id: str, checkpoint: str, mode: str, verdict: str, margin) -> str:
    return json.dumps(
        {
            "row_id": row_id,
            "checkpoint_id": checkpoint,
            "decode_mode": mode,
            "verdict": verdict,
            "margin": margin,
        }
    )


def test_f118_unscored_is_kept_distinct_from_wrong() -> None:
    lines = [
        _history_line("r1", "ck1", "shipped", "right", 1.5),
        _history_line("r1", "ck2", "shipped", "wrong", -0.2),
        _history_line("r2", "ck1", "shipped", "unscored", None),
    ]

    ledger = row_history.build_row_history_ledger(row_history.parse_row_history_jsonl(lines))

    assert ledger[("r1", "shipped")] == {"ck1": "right", "ck2": "wrong"}
    assert ledger[("r2", "shipped")] == {"ck1": "unscored"}
    counts = row_history.count_verdicts(ledger)
    assert counts == {"right": 1, "wrong": 1, "unscored": 1}


def test_f118_duplicate_writes_are_detected_and_refused() -> None:
    lines = [
        _history_line("r1", "ck1", "shipped", "right", 1.0),
        _history_line("r1", "ck1", "shipped", "wrong", -1.0),
    ]
    records = row_history.parse_row_history_jsonl(lines)

    assert row_history.find_duplicate_writes(records) == [("r1", "ck1", "shipped")]
    with pytest.raises(ValueError, match="duplicate"):
        row_history.build_row_history_ledger(records)


def test_f118_reordered_input_keeps_the_same_ledger_identity() -> None:
    lines = [
        _history_line("r1", "ck1", "shipped", "right", 1.0),
        _history_line("r1", "ck2", "shipped", "wrong", -1.0),
        _history_line("r2", "ck1", "constrained", "unscored", None),
        _history_line("r2", "ck2", "constrained", "right", 0.3),
    ]
    shuffled = list(lines)
    random.Random(11).shuffle(shuffled)

    straight = row_history.build_row_history_ledger(row_history.parse_row_history_jsonl(lines))
    reordered = row_history.build_row_history_ledger(row_history.parse_row_history_jsonl(shuffled))

    assert straight == reordered
    assert row_history.ledger_to_canonical_json(straight) == row_history.ledger_to_canonical_json(reordered)


def test_f118_rejects_unknown_verdicts_and_bad_margins() -> None:
    with pytest.raises(ValueError, match="verdict"):
        row_history.parse_row_history_jsonl([_history_line("r1", "ck1", "shipped", "maybe", 0.0)])
    with pytest.raises(ValueError, match="margin"):
        row_history.parse_row_history_jsonl([_history_line("r1", "ck1", "shipped", "right", "high")])
    with pytest.raises(ValueError, match="margin"):
        row_history.parse_row_history_jsonl([_history_line("r1", "ck1", "shipped", "right", None)])


# ---------------------------------------------------------------- F119 flip-flop row flagger


def _matched_runs() -> dict:
    # Seeds are matched: every seed scores the same row ids unless a row is absent (a missing run).
    return {
        "seed_a": {"stable_right": True, "unstable": True, "missing_in_c": True, "stable_wrong": False, "gap": True},
        "seed_b": {"stable_right": True, "unstable": False, "missing_in_c": True, "stable_wrong": False, "gap": None},
        "seed_c": {"stable_right": True, "unstable": True, "stable_wrong": False, "gap": True},
    }


def test_f119_known_unstable_row_is_flagged_and_missing_or_unscored_runs_are_not_flips() -> None:
    report = flip_flop.flag_flip_flop_rows(_matched_runs())

    assert report["flagged_row_ids"] == ["unstable"]
    assert "missing_in_c" not in report["flagged_row_ids"]
    assert "gap" not in report["flagged_row_ids"]
    assert "stable_right" not in report["flagged_row_ids"]
    assert "stable_wrong" not in report["flagged_row_ids"]


def test_f119_sensitivity_reports_accuracy_with_and_without_flagged_rows_and_is_labelled() -> None:
    report = flip_flop.flag_flip_flop_rows(_matched_runs())

    assert report["sensitivity_only"] is True
    with_rows = report["accuracy_with_flagged_rows"]
    without_rows = report["accuracy_without_flagged_rows"]
    # Per seed, over scored rows only. seed_a: 4 of 5 right; without 'unstable' 3 of 4.
    # seed_b: 'gap' is unscored (excluded) and 'missing_in_c' is absent only from seed_c; 2 of 4 right; without
    # 'unstable' (wrong in seed_b) 2 of 3.
    assert with_rows["seed_a"] == pytest.approx(4 / 5)
    assert without_rows["seed_a"] == pytest.approx(3 / 4)
    assert with_rows["seed_b"] == pytest.approx(2 / 4)
    assert without_rows["seed_b"] == pytest.approx(2 / 3)
    assert report["number_of_flagged_rows"] == 1


def test_f119_no_flips_gives_identical_with_and_without_sets() -> None:
    runs = {"s1": {"a": True, "b": False}, "s2": {"a": True, "b": False}}

    report = flip_flop.flag_flip_flop_rows(runs)

    assert report["flagged_row_ids"] == []
    assert report["accuracy_with_flagged_rows"] == report["accuracy_without_flagged_rows"]


def test_f119_rejects_fewer_than_two_seeds() -> None:
    with pytest.raises(ValueError, match="at least two seeds"):
        flip_flop.flag_flip_flop_rows({"only": {"a": True}})


def test_before_e040_selection_fixture_is_exactly_the_approved_133_rows() -> None:
    """Selection-facing examples bind only to the existing 133-row baseline, never probe/eval data."""
    from pathlib import Path

    baseline = Path("experiments/O1_selection_baseline/records_shipped_runtime_injection.jsonl")
    records = [json.loads(line) for line in baseline.read_text().splitlines() if line.strip()]

    assert len(records) == 133
    assert {record["split"] for record in records} == {"selection"}
    assert len({record["row_id"] for record in records}) == 133
