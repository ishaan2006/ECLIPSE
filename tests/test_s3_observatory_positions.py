"""O3 / R03 per-position labels: acceptance test (written before the implementation).

Spec R03 gate: causal shifting, multi-character digits, EOS, padding, inserted runtime tokens, and deleted
generated tokens map correctly; unavailable gold gives null correctness.
Labels: [host] (computed from explicit logits; no model is run by these tests).
"""

from __future__ import annotations

import numpy as np
import pytest

from tools.ffn_observatory.research.positions import (
    LABELS_VERSION,
    align_free_generation,
    label_teacher_forced_positions,
)

PIECES = {
    0: "<pad>",
    1: "<unk>",
    2: "</s>",          # EOS in tok_v1
    3: "<calc>",
    4: "</calc>",
    5: "351",           # multi-character digit piece
    6: "+",
    7: "7",
    8: "▁the",          # word piece with a space marker
    9: "<end>",
    10: "2",
}
EOS = 2


def logits_peaking_at(token_ids_for_targets, vocabulary_size=11, peak=10.0):
    """Logits row t peaks at target token t (for teacher-forced targets)."""
    rows = np.zeros((len(token_ids_for_targets), vocabulary_size))
    for row, token in enumerate(token_ids_for_targets):
        rows[row, token] = peak
    return rows


def test_causal_shift_targets_next_token_and_scores_it_with_previous_logits() -> None:
    tokens = (3, 5, 6, 7, 4)  # <calc> 351 + 7 </calc>
    # logits at input position t must score token t+1, so build logits for targets tokens[1:]
    logits = np.zeros((len(tokens), 11))
    for t in range(len(tokens) - 1):
        logits[t, tokens[t + 1]] = 10.0
    records = label_teacher_forced_positions(
        sample_id="s0", token_ids=tokens, origins=("prompt",) * 5, valid_length=5, logits=logits, piece_text=PIECES,
        eos_id=EOS, decode_mode="shipped", gold_token_ids=tokens[1:],
    )
    assert [r.input_position for r in records] == [0, 1, 2, 3]
    assert [r.target_position for r in records] == [1, 2, 3, 4]
    assert [r.gold_token for r in records] == [5, 6, 7, 4]
    assert [r.predicted_token for r in records] == [5, 6, 7, 4]
    assert all(r.correct is True for r in records)
    assert all(r.gold_margin > 0 for r in records)


def test_multi_character_digit_piece_is_one_target_with_digit_class_and_char_spans() -> None:
    tokens = (3, 5, 4)
    logits = logits_peaking_at([5, 4], vocabulary_size=11)
    logits = np.vstack([logits, np.zeros((1, 11))])[:3]
    records = label_teacher_forced_positions(
        sample_id="s1", token_ids=tokens, origins=("model",) * 3, valid_length=3, logits=logits, piece_text=PIECES,
        eos_id=EOS, decode_mode="shipped",
    )
    digit_record = records[0]
    assert digit_record.gold_token == 5
    assert digit_record.position_class == "digit"
    assert digit_record.class_spans == ((0, 3, "digit"),)  # all three characters of "351"


def test_eos_target_is_labelled_eos_and_kept() -> None:
    tokens = (9, 2)  # <end> </s>
    logits = np.zeros((2, 11))
    logits[0, 2] = 10.0
    records = label_teacher_forced_positions(
        sample_id="s2", token_ids=tokens, origins=("model", "model"), valid_length=2, logits=logits,
        piece_text=PIECES, eos_id=EOS, decode_mode="shipped", gold_token_ids=(EOS,),
    )
    assert len(records) == 1
    assert records[0].gold_token == EOS
    assert records[0].position_class == "eos"
    assert records[0].correct is True


def test_padding_positions_produce_no_records_and_are_never_targets() -> None:
    # valid_length 3 inside a length-6 row: positions 3..5 are padding, even though they hold real IDs
    tokens = (3, 5, 4, 7, 7, 2)
    logits = np.zeros((6, 11))
    records = label_teacher_forced_positions(
        sample_id="s3", token_ids=tokens, origins=("model",) * 6, valid_length=3, logits=logits,
        piece_text=PIECES, eos_id=EOS, decode_mode="shipped",
    )
    assert [r.target_position for r in records] == [1, 2]
    assert all(r.target_position < 3 for r in records)


def test_runtime_inserted_token_is_emitted_with_origin_and_null_correctness() -> None:
    tokens = (3, 5, 4, 10, 4)  # the "2" after </calc> is a runtime result, not a model prediction
    origins = ("model", "model", "model", "runtime", "model")
    logits = np.zeros((5, 11))
    logits[2, 10] = 10.0  # the model would have predicted the runtime token: still not a model-correct digit
    records = label_teacher_forced_positions(
        sample_id="s4", token_ids=tokens, origins=origins, valid_length=5, logits=logits, piece_text=PIECES,
        eos_id=EOS, decode_mode="shipped",
    )
    runtime = [r for r in records if r.origin == "runtime"]
    assert len(runtime) == 1
    assert runtime[0].gold_token == 10
    assert runtime[0].correct is None


def test_unavailable_gold_gives_null_correctness_not_false() -> None:
    tokens = (3, 5, 4)
    logits = logits_peaking_at([5, 4], vocabulary_size=11)
    logits = np.vstack([logits, np.zeros((1, 11))])[:3]
    records = label_teacher_forced_positions(
        sample_id="s5", token_ids=tokens, origins=("model",) * 3, valid_length=3, logits=logits,
        piece_text=PIECES, eos_id=EOS, decode_mode="shipped", gold_token_ids=None,
    )
    assert records and all(r.correct is None for r in records)
    assert all(r.gold_token is not None for r in records)  # teacher-forced target is still the token that follows


def test_missing_logits_give_null_predictions_and_margins() -> None:
    tokens = (3, 5, 4)
    records = label_teacher_forced_positions(
        sample_id="s6", token_ids=tokens, origins=("model",) * 3, valid_length=3, logits=None,
        piece_text=PIECES, eos_id=EOS, decode_mode="shipped",
    )
    assert all(r.predicted_token is None and r.correct is None and r.gold_margin is None for r in records)


def test_space_marker_word_piece_is_classed_other_with_space_span_recorded() -> None:
    tokens = (3, 8, 4)
    logits = np.vstack([logits_peaking_at([8, 4]), np.zeros((1, 11))])[:3]
    records = label_teacher_forced_positions(
        sample_id="s7", token_ids=tokens, origins=("model",) * 3, valid_length=3, logits=logits,
        piece_text=PIECES, eos_id=EOS, decode_mode="shipped",
    )
    assert records[0].position_class == "other"
    # "▁the": the leading marker is a separate space span; the word is an other span
    assert records[0].class_spans == ((0, 1, "space"), (1, 4, "other"))


def test_records_carry_version_and_decode_mode_and_are_deterministic() -> None:
    tokens = (3, 7, 4)
    logits = logits_peaking_at([7, 4])
    logits = np.vstack([logits, np.zeros((1, 11))])[:3]
    first = label_teacher_forced_positions(sample_id="s8", token_ids=tokens, origins=("model",) * 3, valid_length=3,
                                           logits=logits, piece_text=PIECES, eos_id=EOS, decode_mode="shipped")
    second = label_teacher_forced_positions(sample_id="s8", token_ids=tokens, origins=("model",) * 3, valid_length=3,
                                            logits=logits, piece_text=PIECES, eos_id=EOS, decode_mode="shipped")
    assert first == second
    assert all(r.labels_version == LABELS_VERSION and r.decode_mode == "shipped" for r in first)


def test_mismatched_origin_length_is_rejected() -> None:
    with pytest.raises(ValueError, match="origins"):
        label_teacher_forced_positions(sample_id="bad", token_ids=(3, 5, 4), origins=("model",), valid_length=3,
                                       logits=None, piece_text=PIECES, eos_id=EOS, decode_mode="shipped")


def test_canonical_labels_roles_digit_offsets_and_score_provenance() -> None:
    tokens = (3, 5, 6, 7, 4)
    logits = np.zeros((5, 11))
    records = label_teacher_forced_positions(
        sample_id="labels", token_ids=tokens, origins=("prompt", "model", "model", "model", "model"),
        valid_length=5, logits=logits, piece_text=PIECES, eos_id=EOS, decode_mode="sample",
        gold_token_ids=tokens[1:], logits_kind="constraint_masked",
    )
    assert records[0].token_label == "output" and records[0].role == "operand"
    assert records[0].digit_indices == (0, 1, 2)
    assert records[1].role == "operator" and records[1].logits_kind == "constraint_masked"
    assert records[2].role == "operand"
    assert all(record.causal_target_position == record.target_position for record in records)


def test_free_generation_alignment_marks_insertions_and_deletions() -> None:
    records = align_free_generation(
        sample_id="aligned", generated_token_ids=(5, 10, 6), expected_token_ids=(5, 6),
        piece_text=PIECES, eos_id=EOS, decode_mode="sample",
    )
    assert [record.alignment_status for record in records] == ["match", "insert", "match"]
    assert records[1].origin == "runtime" and records[1].gold_token is None and records[1].correct is None
    assert all(record.correct is True for record in (records[0], records[2]))
    deleted = align_free_generation(
        sample_id="deleted", generated_token_ids=(5,), expected_token_ids=(5, 6),
        piece_text=PIECES, eos_id=EOS, decode_mode="sample",
    )
    assert any(record.alignment_status == "delete" and record.gold_token == 6 and record.correct is None
               for record in deleted)


def test_free_generation_unavailable_gold_leaves_correctness_null_and_runtime_null() -> None:
    records = align_free_generation(
        sample_id="no-gold", generated_token_ids=(5, 10), expected_token_ids=None,
        piece_text=PIECES, eos_id=EOS, decode_mode="sample",
    )
    assert all(record.correct is None for record in records)
    assert records[0].alignment_status == "generated"
