"""E040c on-policy rollout components: acceptance test (written before the implementation).

Components: edit-distance reward and random-expert draws (train/e040c_reward.py), per-position reverse KL and
on/off-policy row mixing (train/e040c_gkd.py), and the rollout viewer F76, mix meter F77 and diversity meter F78
under tools/ffn_observatory/research/. All numbers are [host]. CPU only; no model is run and no eval data is read.
"""

from __future__ import annotations

import json
import math
from collections import Counter

import pytest
import torch

from tools.ffn_observatory.research.mix_meter import measure_on_policy_fraction
from tools.ffn_observatory.research.rollout_diversity import measure_rollout_diversity
from tools.ffn_observatory.research.rollout_view import (
    load_rollout_records,
    render_rollout_lines,
    validate_rollout_record,
)
from train.e040c_gkd import (
    mix_on_policy_and_off_policy_rows,
    per_position_reverse_kl_student_to_teacher,
    stable_log_softmax,
)
from train.e040c_reward import (
    DEFAULT_PROBABILITY_OF_RANDOM_EXPERT,
    choose_random_expert_per_layer,
    edit_distance_reward,
    levenshtein_edit_distance,
)

# ---------------------------------------------------------------- reward (hand computed)


def test_reward_one_missing_digit_is_six_sevenths_of_the_way():
    # "351+90" vs "351+905": distance 1 (one insertion), max length 7, reward 1 - 1/7 = 0.857
    assert levenshtein_edit_distance("351+90", "351+905") == 1
    assert round(edit_distance_reward("351+90", "351+905"), 3) == 0.857


def test_reward_identical_expressions_is_one():
    assert edit_distance_reward("66+34", "66+34") == 1.0


def test_reward_fully_wrong_expression_of_distance_six_is_point_one_four_three():
    # "x+y" vs "351+905": the '+' matches; "x"->"351" costs 3 and "y"->"905" costs 3, so distance 6, max length 7
    assert levenshtein_edit_distance("x+y", "351+905") == 6
    assert round(edit_distance_reward("x+y", "351+905"), 3) == 0.143


def test_reward_empty_strings_are_defined_explicitly():
    assert edit_distance_reward("", "") == 1.0  # two empty expressions are identical
    assert edit_distance_reward("", "351+905") == 0.0  # nothing emitted against a real gold expression
    assert edit_distance_reward("351+905", "") == 0.0


def test_reward_rejects_non_string_inputs():
    with pytest.raises(TypeError):
        edit_distance_reward(351, "351+905")
    with pytest.raises(TypeError):
        edit_distance_reward("351+905", None)


# ---------------------------------------------------------------- random expert choice


def test_random_expert_choice_empirical_rate_matches_probability():
    draws = choose_random_expert_per_layer(
        number_of_layers=1, number_of_experts=8, probability_of_random_expert=0.1, seed=12345
    )
    assert len(draws) == 1
    rate_draws = [
        choose_random_expert_per_layer(
            number_of_layers=5, number_of_experts=8, probability_of_random_expert=0.1, seed=seed
        )
        for seed in range(4000)
    ]
    random_flags = [choice is not None for draw in rate_draws for choice in draw]
    empirical_rate = sum(random_flags) / len(random_flags)
    assert abs(empirical_rate - 0.1) < 0.01  # 20,000 layer draws; standard error about 0.002


def test_random_expert_default_probability_is_point_one():
    assert DEFAULT_PROBABILITY_OF_RANDOM_EXPERT == 0.1


def test_random_expert_choice_is_reproducible_with_a_seed_and_changes_with_the_seed():
    first = choose_random_expert_per_layer(6, 4, 0.5, seed=7)
    second = choose_random_expert_per_layer(6, 4, 0.5, seed=7)
    other = choose_random_expert_per_layer(6, 4, 0.5, seed=8)
    assert first == second
    assert first != other


def test_random_expert_choice_returns_valid_indices_and_respects_extreme_probabilities():
    never = choose_random_expert_per_layer(10, 4, 0.0, seed=1)
    always = choose_random_expert_per_layer(10, 4, 1.0, seed=1)
    assert all(choice is None for choice in never)
    assert all(isinstance(choice, int) and 0 <= choice < 4 for choice in always)
    assert set(always) <= {0, 1, 2, 3}


def test_random_expert_choice_fails_fast_on_bad_inputs():
    with pytest.raises(ValueError):
        choose_random_expert_per_layer(0, 4, 0.1, seed=1)
    with pytest.raises(ValueError):
        choose_random_expert_per_layer(3, 0, 0.1, seed=1)
    with pytest.raises(ValueError):
        choose_random_expert_per_layer(3, 4, 1.5, seed=1)


# ---------------------------------------------------------------- reverse KL and stable log-softmax


def test_identical_distributions_give_zero_reverse_kl():
    logits = torch.tensor([[0.3, -1.2, 2.5, 0.0], [1.0, 1.0, 1.0, 1.0]])
    kl = per_position_reverse_kl_student_to_teacher(logits, logits.clone())
    assert kl.shape == (2,)
    assert torch.all(kl.abs() < 1e-6)


def test_reverse_kl_matches_hand_computed_value():
    # student p = [0.5, 0.5]; teacher p = [0.25, 0.75]
    # KL(student || teacher) = 0.5*ln(0.5/0.25) + 0.5*ln(0.5/0.75) = 0.5*ln2 - 0.5*ln(1.5) = 0.143841
    student_logits = torch.tensor([[0.0, 0.0]])
    teacher_logits = torch.tensor([[0.0, math.log(3.0)]])
    kl = per_position_reverse_kl_student_to_teacher(student_logits, teacher_logits)
    expected = 0.5 * math.log(2.0) + 0.5 * math.log(2.0 / 3.0)
    assert abs(kl.item() - expected) < 1e-5
    assert abs(kl.item() - 0.143841) < 1e-5


def test_reverse_kl_is_non_negative_per_position_and_keeps_batch_shape():
    generator = torch.Generator().manual_seed(0)
    student_logits = torch.randn(2, 5, 9, generator=generator)
    teacher_logits = torch.randn(2, 5, 9, generator=generator)
    kl = per_position_reverse_kl_student_to_teacher(student_logits, teacher_logits)
    assert kl.shape == (2, 5)
    assert torch.all(kl >= -1e-6)


def test_no_gradient_flows_through_the_teacher():
    student_logits = torch.tensor([[0.2, -0.4, 1.1]], requires_grad=True)
    teacher_logits = torch.tensor([[0.5, 0.1, -0.3]], requires_grad=True)
    per_position_reverse_kl_student_to_teacher(student_logits, teacher_logits).sum().backward()
    assert student_logits.grad is not None and torch.any(student_logits.grad != 0)
    assert teacher_logits.grad is None


def test_stable_log_softmax_survives_large_logits_and_matches_shifted_reference():
    large = torch.tensor([[1000.0, 1001.0, 999.0]], dtype=torch.float64)
    result = stable_log_softmax(large)
    assert torch.all(torch.isfinite(result))
    reference = torch.log_softmax(large - 1000.0, dim=-1)
    assert torch.allclose(result, reference, atol=1e-12)
    assert torch.allclose(result.exp().sum(dim=-1), torch.ones(1, dtype=torch.float64))


# ---------------------------------------------------------------- on-policy / off-policy mix


ON_POLICY_ROWS = [f"on_{index:02d}" for index in range(10)]
OFF_POLICY_ROWS = [f"off_{index:02d}" for index in range(10)]


def test_mix_fraction_is_exact_on_a_fixed_batch_of_ten_at_both_lambdas():
    for lambda_value, expected_on_policy_count in ((0.3, 3), (0.6, 6)):
        batch = mix_on_policy_and_off_policy_rows(
            ON_POLICY_ROWS, OFF_POLICY_ROWS, batch_size_rows=10, lambda_on_policy=lambda_value, seed=5
        )
        assert len(batch) == 10
        sources = Counter(source for source, _ in batch)
        assert sources["on_policy"] == expected_on_policy_count
        assert sources["off_policy"] == 10 - expected_on_policy_count
        row_ids = [row_id for _, row_id in batch]
        assert len(set(row_ids)) == 10  # no row used twice in one batch


def test_mix_draws_rows_only_from_their_own_pool():
    batch = mix_on_policy_and_off_policy_rows(
        ON_POLICY_ROWS, OFF_POLICY_ROWS, batch_size_rows=10, lambda_on_policy=0.6, seed=9
    )
    for source, row_id in batch:
        assert row_id in (ON_POLICY_ROWS if source == "on_policy" else OFF_POLICY_ROWS)


def test_mix_is_reproducible_with_a_seed():
    first = mix_on_policy_and_off_policy_rows(ON_POLICY_ROWS, OFF_POLICY_ROWS, 10, 0.3, seed=2)
    second = mix_on_policy_and_off_policy_rows(ON_POLICY_ROWS, OFF_POLICY_ROWS, 10, 0.3, seed=2)
    assert first == second


def test_mix_fails_fast_when_the_ratio_cannot_be_exact_or_a_pool_is_too_small():
    with pytest.raises(ValueError):
        mix_on_policy_and_off_policy_rows(ON_POLICY_ROWS, OFF_POLICY_ROWS, 10, 0.25, seed=1)  # 2.5 rows
    with pytest.raises(ValueError):
        mix_on_policy_and_off_policy_rows(ON_POLICY_ROWS[:2], OFF_POLICY_ROWS, 10, 0.6, seed=1)
    with pytest.raises(ValueError):
        mix_on_policy_and_off_policy_rows(ON_POLICY_ROWS, OFF_POLICY_ROWS, 10, 1.2, seed=1)


# ---------------------------------------------------------------- F76 rollout viewer


def _write_rollouts(path, records):
    path.write_text("".join(json.dumps(record) + "\n" for record in records), encoding="utf-8")


def test_rollout_viewer_reads_saved_rollouts_and_shows_reward(tmp_path):
    rollouts_path = tmp_path / "rollouts.jsonl"
    _write_rollouts(
        rollouts_path,
        [
            {"prompt_id": "p1", "rollout_index": 0, "student_expression": "351+90", "gold_expression": "351+905"},
            {"prompt_id": "p1", "rollout_index": 1, "student_expression": "66+34", "gold_expression": "66+34"},
        ],
    )
    records = load_rollout_records(rollouts_path)
    assert [record["prompt_id"] for record in records] == ["p1", "p1"]
    lines = render_rollout_lines(records)
    assert any("reward 0.857" in line and "351+90" in line for line in lines)
    assert any("reward 1.000" in line for line in lines)


def test_rollout_viewer_rejects_records_missing_required_fields(tmp_path):
    rollouts_path = tmp_path / "bad.jsonl"
    _write_rollouts(rollouts_path, [{"prompt_id": "p1", "student_expression": "1+1"}])
    with pytest.raises(ValueError):
        load_rollout_records(rollouts_path)


def test_rollout_viewer_exposes_context_and_kl_estimator_metadata():
    record = {
        "prompt_id": "p", "rollout_index": 0, "student_expression": "1+2", "gold_expression": "1+2",
        "context_id": "ctx", "context_origin": "runtime_injected", "student_token_ids": [1, 2, 3],
        "student_scores": [-0.1], "teacher_scores": [-0.2], "reverse_kl": -0.1,
        "kl_estimator": "sampled_log_ratio", "validity": "valid",
    }
    line = render_rollout_lines([validate_rollout_record(record, "fixture")])[0]
    assert "context='ctx'/runtime_injected" in line
    assert "exact_full_vocab_kl=false" in line


# ---------------------------------------------------------------- F77 mix meter


def test_mix_meter_counts_on_policy_fraction_per_batch_and_overall():
    batches = [
        {"batch_index": 0, "row_source": "on_policy"},
        {"batch_index": 0, "row_source": "off_policy"},
        {"batch_index": 0, "row_source": "off_policy"},
        {"batch_index": 1, "row_source": "on_policy"},
        {"batch_index": 1, "row_source": "on_policy"},
        {"batch_index": 1, "row_source": "off_policy"},
    ]
    summary = measure_on_policy_fraction(batches, target_lambda_on_policy=0.3)
    assert summary["per_batch_on_policy_fraction"] == {0: 1 / 3, 1: 2 / 3}
    assert summary["overall_on_policy_fraction"] == 0.5
    assert summary["overall_on_policy_rows"] == 3
    assert summary["total_rows"] == 6


def test_mix_meter_keeps_row_and_token_ratios_distinct():
    rows = [
        {"batch_index": 0, "row_source": "on_policy", "loss_token_count": 2},
        {"batch_index": 0, "row_source": "off_policy", "loss_token_count": 8},
    ]
    report = measure_on_policy_fraction(rows, 0.5)
    assert report["overall_on_policy_fraction"] == 0.5
    assert report["overall_on_policy_loss_token_fraction"] == 0.2
    assert report["ratio_basis"] == "rows"


def test_mix_meter_rejects_unknown_row_sources():
    with pytest.raises(ValueError):
        measure_on_policy_fraction([{"batch_index": 0, "row_source": "teacher_forced"}], 0.3)


# ---------------------------------------------------------------- F78 rollout diversity meter


def test_rollout_diversity_counts_distinct_raw_and_normalized_expressions_per_prompt():
    records = [
        {"prompt_id": "p1", "rollout_index": 0, "student_expression": "351+90", "gold_expression": "351+905"},
        {"prompt_id": "p1", "rollout_index": 1, "student_expression": "351+90", "gold_expression": "351+905"},
        {"prompt_id": "p1", "rollout_index": 2, "student_expression": "351 + 90", "gold_expression": "351+905"},
        {"prompt_id": "p1", "rollout_index": 3, "student_expression": "351+905", "gold_expression": "351+905"},
        {"prompt_id": "p2", "rollout_index": 0, "student_expression": "66+34", "gold_expression": "66+34"},
    ]
    report = {row["prompt_id"]: row for row in measure_rollout_diversity(records)}
    assert report["p1"]["rollouts"] == 4
    assert report["p1"]["distinct_raw_expressions"] == 3  # "351+90", "351 + 90", "351+905"
    assert report["p1"]["distinct_normalized_expressions"] == 2  # whitespace removed: "351+90", "351+905"
    assert report["p2"]["rollouts"] == 1
    assert report["p2"]["distinct_raw_expressions"] == 1
    assert report["p2"]["distinct_normalized_expressions"] == 1
