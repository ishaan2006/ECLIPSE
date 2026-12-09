import numpy as np
import pytest

from tools.ffn_observatory.research.pointer_hit_curves import pointer_hit_curves


def _row(row_id, values, digits, head_ids=("layer0.head0",)):
    return {
        "row_id": row_id,
        "probabilities": np.asarray(values, dtype=float),
        "head_ids": head_ids,
        "digits": digits,
    }


def test_curve_has_hand_computed_hit_mass_opportunities_and_cluster_interval():
    rows = [
        _row("a", [[[1.0, 0.0], [0.25, 0.75]]], [
            {"digit_index": 0, "number_length": 1, "query": 1, "source_keys": [0]},
            {"digit_index": 0, "number_length": 2, "query": 1, "source_keys": [0]},
        ]),
        _row("b", [[[1.0, 0.0], [0.6, 0.4]]], [
            {"digit_index": 0, "number_length": 1, "query": 1, "source_keys": [0]},
        ]),
    ]
    result = pointer_hit_curves(rows, head_ids=("layer0.head0",), resamples=200, seed=17)
    one_digit = result["curves"][0]
    assert (one_digit["digit_index"], one_digit["number_length"]) == (0, 1)
    assert one_digit["opportunities"] == 2
    assert one_digit["eligible_alignments"] == 2
    assert one_digit["pointer_hit_count"] == 1
    assert one_digit["pointer_hit_rate"] == 0.5
    assert one_digit["source_attention_mass_mean"] == pytest.approx(0.425)
    assert one_digit["pointer_hit_rate_interval"] == [0.0, 1.0]


def test_zero_opportunity_metric_is_null_and_alignment_missing_is_not_zero():
    rows = [_row("empty", [[[1.0, 0.0], [0.5, 0.5]]], [
        {"digit_index": 0, "number_length": 2, "query": 1, "source_keys": []},
    ])]
    cell = pointer_hit_curves(rows, head_ids=("layer0.head0",))["curves"][0]
    assert cell["opportunities"] == 1
    assert cell["eligible_alignments"] == 0
    assert cell["unavailable_source_alignments"] == 1
    assert cell["pointer_hit_count"] is None
    assert cell["pointer_hit_rate"] is None
    assert cell["source_attention_mass_mean"] is None
    assert cell["pointer_hit_rate_interval"] is None


def test_refuses_noncausal_probabilities_and_malformed_or_misidentified_heads():
    digit = [{"digit_index": 0, "number_length": 1, "query": 1, "source_keys": [0]}]
    noncausal = _row("bad", [[[0.5, 0.5], [0.0, 1.0]]], digit)
    noncausal["probabilities"][0, 0, 1] = 0.5
    noncausal["probabilities"][0, 0, 0] = 0.5
    with pytest.raises(ValueError, match="future"):
        pointer_hit_curves([noncausal], head_ids=("layer0.head0",))
    malformed = _row("shape", [[[1.0, 0.0], [0.5, 0.5]]], digit, head_ids=())
    with pytest.raises(ValueError, match="head_ids"):
        pointer_hit_curves([malformed], head_ids=("layer0.head0",))
    wrong_identity = _row("identity", [[[1.0, 0.0], [0.5, 0.5]]], digit, head_ids=("layer8.head7",))
    with pytest.raises(ValueError, match="do not match"):
        pointer_hit_curves([wrong_identity], head_ids=("layer0.head0",))


def test_ambiguous_alignments_contribute_opportunity_but_not_hit_rate():
    row = _row("ambiguous", [[[1.0, 0.0], [0.5, 0.5]]], [
        {"digit_index": 0, "number_length": 1, "query": 1, "source_keys": [0, 1], "ambiguous": True},
    ])
    cell = pointer_hit_curves([row], head_ids=("layer0.head0",))["curves"][0]
    assert cell["opportunities"] == 1
    assert cell["ambiguous_alignments"] == 1
    assert cell["eligible_alignments"] == 0
    assert cell["pointer_hit_rate"] is None
