"""E040a/E040b training objectives and their O74/O75/O35/O36 diagnostic tools: acceptance tests [host, CPU only].

Written before the implementation. No model is run and no checkpoint is loaded; every input is a hand-written tensor or list.
"""

from __future__ import annotations

import math

import pytest
import torch

from tools.ffn_observatory.research.forgetting import build_forgetting_report
from tools.ffn_observatory.research.token_curves import build_token_learning_curves
from tools.ffn_observatory.research.token_weight_view import (
    build_token_weight_rows,
    render_token_weight_table,
)
from train.e040_loss import error_gated_objective
from train.e040_weights import (
    bucket_weights_for_kl_budget,
    count_prior_ngram_occurrences,
    repetition_weight_from_prior_occurrences,
    token_repetition_weights,
)

# ---------------------------------------------------------------- E040a error-gated loss

def test_error_gated_loss_matches_hand_computed_three_token_example() -> None:
    # Token 0: logits [0, 0], target 0. Tie resolves to the first maximum (0): correct.
    # Token 1: logits [0, 1], target 0. Argmax 1 is wrong. CE = log(1 + e).
    # Token 2: logits [1, 0], target 1. Argmax 0 is wrong, but the mask is 0, so it must not count anywhere.
    logits = torch.tensor([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0]], dtype=torch.float64)
    targets = torch.tensor([0, 0, 1])
    base_loss_per_token = torch.tensor([0.2, 0.5, 9.0], dtype=torch.float64)
    loss_mask = torch.tensor([1.0, 1.0, 0.0], dtype=torch.float64)

    result = error_gated_objective(logits, targets, base_loss_per_token, loss_mask, gated_coefficient_lambda=0.5)

    base_mean_hand = (0.2 + 0.5) / 2                      # unmasked tokens only
    gated_mean_hand = math.log(1.0 + math.e)              # only token 1 is an unmasked error
    total_hand = base_mean_hand + 0.5 * gated_mean_hand   # = 1.00663084...
    assert float(result["total"]) == pytest.approx(total_hand, abs=1e-12)
    assert float(result["base_term"]) == pytest.approx(base_mean_hand, abs=1e-12)
    assert float(result["gated_term"]) == pytest.approx(gated_mean_hand, abs=1e-12)
    assert result["gated_token_count"] == 1
    assert result["unmasked_token_count"] == 2


def test_masked_tokens_never_contribute_even_when_they_are_wrong() -> None:
    logits = torch.tensor([[0.0, 1.0], [0.0, 1.0]], dtype=torch.float64)
    targets = torch.tensor([0, 0])
    base_loss_per_token = torch.tensor([0.5, 0.5], dtype=torch.float64)
    unmasked_only = error_gated_objective(logits, targets, base_loss_per_token, torch.tensor([1.0, 0.0], dtype=torch.float64), 1.0)
    # Token 1 is wrong and has a huge base loss, but its mask is 0: changing it must change nothing.
    perturbed = error_gated_objective(
        torch.tensor([[0.0, 1.0], [9.0, -9.0]], dtype=torch.float64),
        targets,
        torch.tensor([0.5, 1000.0], dtype=torch.float64),
        torch.tensor([1.0, 0.0], dtype=torch.float64),
        1.0,
    )
    assert float(perturbed["total"]) == pytest.approx(float(unmasked_only["total"]), abs=1e-12)


def test_all_correct_batch_gives_zero_gated_term_and_plain_loss() -> None:
    logits = torch.tensor([[2.0, 0.0], [0.0, 3.0], [5.0, 1.0]], dtype=torch.float64)
    targets = torch.tensor([0, 1, 0])
    base_loss_per_token = torch.tensor([0.4, 0.1, 0.7], dtype=torch.float64)
    loss_mask = torch.ones(3, dtype=torch.float64)

    result = error_gated_objective(logits, targets, base_loss_per_token, loss_mask, gated_coefficient_lambda=1.0)

    assert result["gated_token_count"] == 0
    assert float(result["gated_term"]) == 0.0
    assert float(result["total"]) == pytest.approx((0.4 + 0.1 + 0.7) / 3, abs=1e-12)


def test_lambda_zero_reduces_to_base_loss_even_with_errors() -> None:
    logits = torch.tensor([[0.0, 1.0], [2.0, 0.0]], dtype=torch.float64)
    result = error_gated_objective(
        logits,
        torch.tensor([0, 0]),
        torch.tensor([0.3, 0.9], dtype=torch.float64),
        torch.ones(2, dtype=torch.float64),
        gated_coefficient_lambda=0.0,
    )
    assert float(result["total"]) == pytest.approx(0.6, abs=1e-12)


def test_error_gated_loss_rejects_bad_inputs() -> None:
    logits = torch.zeros(2, 3, dtype=torch.float64)
    targets = torch.tensor([0, 1])
    base = torch.ones(2, dtype=torch.float64)
    mask = torch.ones(2, dtype=torch.float64)
    with pytest.raises(ValueError):
        error_gated_objective(logits, targets, base, mask, gated_coefficient_lambda=-0.5)
    with pytest.raises(ValueError):
        error_gated_objective(logits, torch.tensor([0, 3]), base, mask, gated_coefficient_lambda=1.0)
    with pytest.raises(ValueError):
        error_gated_objective(logits, targets, base, torch.tensor([1.0, 0.5], dtype=torch.float64), gated_coefficient_lambda=1.0)
    with pytest.raises(ValueError):
        error_gated_objective(logits, targets, base, torch.zeros(2, dtype=torch.float64), gated_coefficient_lambda=1.0)


# ---------------------------------------------------------------- E040b(a) n-gram repetition weight

@pytest.mark.parametrize(
    ("prior_occurrences", "expected_weight"),
    [(0, 1.0), (1, 0.5), (3, 0.25), (10, 1.0 / 11.0)],
)
def test_repetition_weight_is_one_over_one_plus_prior_occurrences_before_floor(prior_occurrences, expected_weight) -> None:
    assert repetition_weight_from_prior_occurrences(prior_occurrences, floor=0.0) == pytest.approx(expected_weight, abs=1e-12)


def test_repetition_floor_clips_only_from_below() -> None:
    assert repetition_weight_from_prior_occurrences(10, floor=0.2) == pytest.approx(0.2)
    assert repetition_weight_from_prior_occurrences(10, floor=0.05) == pytest.approx(1.0 / 11.0, abs=1e-12)
    assert repetition_weight_from_prior_occurrences(0, floor=0.2) == 1.0


def test_repetition_weight_rejects_negative_counts_and_bad_floor() -> None:
    with pytest.raises(ValueError):
        repetition_weight_from_prior_occurrences(-1, floor=0.2)
    with pytest.raises(ValueError):
        repetition_weight_from_prior_occurrences(2, floor=1.5)


def test_prior_ngram_occurrences_count_every_start_position_in_history_only() -> None:
    history = [[1, 2, 3, 1, 2], [2, 1, 2]]
    assert count_prior_ngram_occurrences((1, 2), history) == 3  # 2 in the first sequence, 1 in the second


def test_token_weights_follow_documented_boundary_and_padding_rules() -> None:
    history = [[1, 2, 1, 2]]
    rows = token_repetition_weights([5, 1, 2, 7], history, n=2, floor=0.05, padding_token_id=None)
    # Position 0 has no full bigram: no evidence, weight 1.0, f undefined.
    assert rows[0]["prior_occurrences"] is None and rows[0]["weight"] == 1.0
    # Bigram (5, 1) never occurs in history: f = 0.
    assert rows[1]["prior_occurrences"] == 0 and rows[1]["weight"] == 1.0
    # Bigram (1, 2) occurs twice in history: f = 2, weight 1/3.
    assert rows[2]["prior_occurrences"] == 2 and rows[2]["weight"] == pytest.approx(1.0 / 3.0, abs=1e-12)
    # Bigram (2, 7) never occurs: f = 0.
    assert rows[3]["prior_occurrences"] == 0

    padded = token_repetition_weights([0, 1, 2], history, n=2, floor=0.05, padding_token_id=0)
    assert padded[1]["prior_occurrences"] is None and padded[1]["weight"] == 1.0  # bigram crosses padding


# ---------------------------------------------------------------- E040b(b) bucket softmax weights

def test_bucket_weights_match_spec_example_and_hit_the_kl_budget() -> None:
    errors = [0, 0, 0, 0, 1, 0, 3, 0]
    result = bucket_weights_for_kl_budget(errors, kl_budget_nats=math.log(2))

    assert result["beta"] == pytest.approx(0.87, abs=0.01)
    weights = result["weights"]
    assert len(weights) == len(errors)
    # Six zero-error buckets share one weight of about 0.37 (the spec text says five; the input has six zeros).
    for index in (0, 1, 2, 3, 5, 7):
        assert weights[index] == pytest.approx(0.37, abs=0.01)
    assert weights[4] == pytest.approx(0.87, abs=0.01)
    assert weights[6] == pytest.approx(4.93, abs=0.01)
    assert sum(weights) / len(weights) == pytest.approx(1.0, abs=0.01)
    assert result["achieved_kl_nats"] == pytest.approx(math.log(2), abs=1e-6)


def test_zero_budget_reproduces_uniform_baseline() -> None:
    result = bucket_weights_for_kl_budget([0, 2, 5], kl_budget_nats=0.0)
    assert result["beta"] == 0.0
    assert result["weights"] == pytest.approx([1.0, 1.0, 1.0])
    assert result["achieved_kl_nats"] == pytest.approx(0.0, abs=1e-12)


def test_bucket_weights_are_finite_nonnegative_and_normalised_under_uniform_baseline() -> None:
    result = bucket_weights_for_kl_budget([0.0, 0.25, 4.0, 1.5, 0.0], kl_budget_nats=0.5)
    weights = result["weights"]
    assert all(math.isfinite(weight) and weight >= 0.0 for weight in weights)
    assert sum(weights) / len(weights) == pytest.approx(1.0, abs=1e-9)
    assert result["achieved_kl_nats"] == pytest.approx(0.5, abs=1e-6)


def test_unreachable_budgets_fail_fast() -> None:
    with pytest.raises(ValueError):
        bucket_weights_for_kl_budget([2.0, 2.0, 2.0], kl_budget_nats=0.1)  # no error signal: only uniform is reachable
    with pytest.raises(ValueError):
        bucket_weights_for_kl_budget([1.0, 1.0, 0.0, 0.0], kl_budget_nats=math.log(2))  # limit is ln 2, not reached
    with pytest.raises(ValueError):
        bucket_weights_for_kl_budget([0.0, -1.0], kl_budget_nats=0.1)
    with pytest.raises(ValueError):
        bucket_weights_for_kl_budget([], kl_budget_nats=0.1)


# ---------------------------------------------------------------- O35 per-token learning curves

PROBE_ROW_IDS = ["row_a", "row_b", "row_c"]


def test_learning_curves_report_denominators_and_null_for_missing_checkpoints() -> None:
    curves = build_token_learning_curves(
        PROBE_ROW_IDS,
        {
            0: {"row_a": True, "row_b": False, "row_c": None},
            100: None,
            200: {"row_a": True, "row_b": True, "row_c": False},
        },
    )
    by_step = {point["step"]: point for point in curves["checkpoints"]}
    assert by_step[0]["scored_rows"] == 2 and by_step[0]["correct_rows"] == 1
    assert by_step[0]["accuracy"] == pytest.approx(0.5)
    assert by_step[100]["status"] == "missing" and by_step[100]["accuracy"] is None
    assert by_step[200]["accuracy"] == pytest.approx(2 / 3)
    assert curves["rows"]["row_a"] == [True, None, True]
    assert curves["rows"]["row_c"] == [None, None, False]


def test_learning_curve_identity_does_not_depend_on_insertion_order() -> None:
    forward = build_token_learning_curves(PROBE_ROW_IDS, {0: {"row_a": True, "row_b": False}, 10: {"row_a": False, "row_b": True}})
    reversed_order = build_token_learning_curves(PROBE_ROW_IDS, {10: {"row_b": True, "row_a": False}, 0: {"row_b": False, "row_a": True}})
    assert forward == reversed_order


def test_learning_curves_reject_rows_outside_the_frozen_probe_set() -> None:
    with pytest.raises(ValueError):
        build_token_learning_curves(PROBE_ROW_IDS, {0: {"row_a": True, "row_z": True}})


# ---------------------------------------------------------------- O36 forgetting tracker

ROW_CATEGORIES = {"r1": "math", "r2": "math", "r3": "names"}


def test_forgetting_places_learned_then_lost_row_in_the_right_interval() -> None:
    report = build_forgetting_report(
        ROW_CATEGORIES,
        {
            0: {"r1": False, "r2": False, "r3": True},
            10: {"r1": True, "r2": False, "r3": True},    # r1 gained in 0 -> 10
            20: {"r1": False, "r2": True, "r3": None},    # r1 forgotten and r2 gained in 10 -> 20
        },
    )
    first, second = report["intervals"]
    assert (first["from_step"], first["to_step"]) == (0, 10)
    assert first["gained"] == 1 and first["forgotten"] == 0 and first["both_scored"] == 3

    assert (second["from_step"], second["to_step"]) == (10, 20)
    assert second["forgotten"] == 1 and second["gained"] == 1
    assert second["both_scored"] == 2          # r3 is unscored at step 20, so it is excluded from this denominator
    assert second["unscored_in_either"] == 1
    assert second["by_category"]["math"] == {"both_scored": 2, "gained": 1, "forgotten": 1}
    assert second["by_category"]["names"]["both_scored"] == 0


def test_forgetting_checkpoint_accuracy_is_null_for_categories_with_no_scored_rows() -> None:
    report = build_forgetting_report(
        ROW_CATEGORIES,
        {0: {"r1": True, "r2": False, "r3": True}, 10: {"r1": True, "r2": True, "r3": None}},
    )
    accuracy_at_10 = report["checkpoints"][1]["accuracy_by_category"]
    assert accuracy_at_10["math"] == pytest.approx(1.0)
    assert accuracy_at_10["names"] is None  # unknown, not perfect or zero


def test_forgetting_does_not_bridge_a_missing_checkpoint() -> None:
    report = build_forgetting_report(
        ROW_CATEGORIES,
        {0: {"r1": True, "r2": True, "r3": True}, 10: None, 20: {"r1": False, "r2": True, "r3": True}},
    )
    assert report["intervals"] == []
    assert report["missing_checkpoint_steps"] == [10]


def test_forgetting_rejects_rows_outside_the_frozen_dev_set() -> None:
    with pytest.raises(ValueError):
        build_forgetting_report(ROW_CATEGORIES, {0: {"r1": True, "intruder": False}})


# ---------------------------------------------------------------- O74 token weight inspector

def test_token_weight_table_shows_ngram_exposure_and_weight_per_target() -> None:
    # History is earlier sequences only, so both (1, 2) targets see f = 1 from the single history sequence.
    rows = build_token_weight_rows([5, 1, 2, 1, 2], history_sequences=[[1, 2]], n=2, floor=0.05)
    weight_by_position = {row["position"]: row["weight"] for row in rows}
    assert weight_by_position[0] == 1.0                    # no full bigram at the sequence start
    assert weight_by_position[2] == pytest.approx(0.5)     # (1, 2): f = 1, weight 1/(1+1)
    assert weight_by_position[3] == 1.0                    # (2, 1): f = 0
    assert weight_by_position[4] == pytest.approx(0.5)
    rendered = render_token_weight_table(rows)
    for column in ("position", "ngram", "f", "weight"):
        assert column in rendered
