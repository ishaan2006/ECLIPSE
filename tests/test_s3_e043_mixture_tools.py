"""Acceptance tests for the E043 mixture and soup tools (O39, F89-F93), gap cases beyond the wave-2 file.

Hand-checked values are written in the tests. Nothing here trains a model or reads an eval or probe split.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch
from torch import nn

from tools.ffn_observatory.research import branch_alignment as alignment
from tools.ffn_observatory.research import layer_lr_tiers as tiers
from tools.ffn_observatory.research import recipe_archive as archive
from tools.ffn_observatory.research import soup


def _scheffe_loss(points: np.ndarray) -> np.ndarray:
    # Known quadratic: 1.0 x1 + 2.0 x2 + 3.0 x3 + 4.0 x1x2 - 2.0 x1x3 + 1.5 x2x3
    x1, x2, x3 = points[:, 0], points[:, 1], points[:, 2]
    return 1.0 * x1 + 2.0 * x2 + 3.0 * x3 + 4.0 * x1 * x2 - 2.0 * x1 * x3 + 1.5 * x2 * x3


def _simplex_points(count: int, components: int, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).dirichlet(np.ones(components), size=count)


# ----------------------------------------------------------------------------------------------------------------------
# O39 checkpoint interpolation and soup
# ----------------------------------------------------------------------------------------------------------------------


def _mlp_state(seed: int) -> dict[str, torch.Tensor]:
    torch.manual_seed(seed)
    return {name: tensor.clone() for name, tensor in nn.Linear(3, 2).state_dict().items()}


def test_soup_of_two_identical_checkpoints_equals_the_checkpoint() -> None:
    state = _mlp_state(1)
    copies = [{k: v.clone() for k, v in state.items()}, {k: v.clone() for k, v in state.items()}]
    uniform = soup.soup_checkpoints(copies, [1.0, 1.0], buffer_keys=set())
    for name in state:
        assert torch.equal(uniform.state[name], state[name]), name
    weighted = soup.soup_checkpoints(copies, [0.3, 0.7], buffer_keys=set())
    for name in state:
        assert torch.allclose(weighted.state[name], state[name], rtol=0.0, atol=1e-7), name


def test_interpolation_between_identical_checkpoints_is_the_checkpoint_at_every_coefficient() -> None:
    state = _mlp_state(2)
    copy = {k: v.clone() for k, v in state.items()}
    for coefficient in (0.0, 0.25, 0.5, 1.0):
        result = soup.interpolate_checkpoints(state, copy, coefficient, buffer_keys=set())
        for name in state:
            assert torch.allclose(result.state[name], state[name], rtol=0.0, atol=1e-7), (coefficient, name)


# ----------------------------------------------------------------------------------------------------------------------
# F90 quadratic mixture fit on the whole archive
# ----------------------------------------------------------------------------------------------------------------------


def _archive_from_points(points: np.ndarray, rewards: np.ndarray, metric: str = "sel_acc") -> archive.RecipeArchive:
    recipe_archive = archive.RecipeArchive()
    for mixture, reward in zip(points, rewards):
        recipe_archive.add_recipe(mixture.tolist(), parent_hashes=[], reward_metric=metric, reward=float(reward))
    return recipe_archive


def test_quadratic_fit_on_the_whole_archive_recovers_the_known_quadratic() -> None:
    points = _simplex_points(40, 3, seed=11)
    # Archive rewards are higher-is-better, so the fit sees the negated reward. Reward = -loss makes it the known loss.
    recipe_archive = _archive_from_points(points, -_scheffe_loss(points))
    fit = archive.fit_quadratic_on_archive(recipe_archive, ridge_lambda=1e-10)
    assert fit.status == "ok"
    assert fit.coefficients == pytest.approx([1.0, 2.0, 3.0, 4.0, -2.0, 1.5], abs=1e-5)


def test_archive_fit_refuses_mixed_reward_metrics() -> None:
    recipe_archive = archive.RecipeArchive()
    recipe_archive.add_recipe([1.0, 0.0, 0.0], parent_hashes=[], reward_metric="sel_acc", reward=0.5)
    recipe_archive.add_recipe([0.0, 1.0, 0.0], parent_hashes=[], reward_metric="loss_nll", reward=0.5)
    with pytest.raises(ValueError, match="mixes reward metrics"):
        archive.fit_quadratic_on_archive(recipe_archive, ridge_lambda=1e-6)


def test_archive_fit_on_empty_archive_is_refused() -> None:
    with pytest.raises(ValueError, match="empty"):
        archive.fit_quadratic_on_archive(archive.RecipeArchive(), ridge_lambda=1e-6)


def test_archive_fit_with_too_few_recipes_reports_insufficient_evidence() -> None:
    points = _simplex_points(4, 3, seed=12)
    fit = archive.fit_quadratic_on_archive(_archive_from_points(points, -_scheffe_loss(points)), ridge_lambda=1e-6)
    assert fit.status == "insufficient_evidence"


# ----------------------------------------------------------------------------------------------------------------------
# F91 recipe archive: split guard, dimensions, novelty ranking, proposals
# ----------------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("forbidden_split", ["probe", "final_eval", "training"])
def test_rewards_from_a_non_selection_split_cannot_enter_the_archive(forbidden_split: str) -> None:
    recipe_archive = archive.RecipeArchive()
    with pytest.raises(ValueError, match="cannot enter the recipe archive"):
        recipe_archive.add_recipe([0.5, 0.5], parent_hashes=[], reward_metric="sel_acc", reward=0.9,
                                  reward_split=forbidden_split)
    assert recipe_archive.recipes == {}


def test_mixture_with_different_coordinate_count_is_refused_not_truncated() -> None:
    recipe_archive = archive.RecipeArchive()
    recipe_archive.add_recipe([1.0, 0.0, 0.0], parent_hashes=[], reward_metric="sel_acc", reward=0.5)
    with pytest.raises(ValueError, match="coordinates"):
        recipe_archive.add_recipe([0.5, 0.5], parent_hashes=[], reward_metric="sel_acc", reward=0.5)
    with pytest.raises(ValueError, match="coordinates"):
        recipe_archive.novelty_distance([0.5, 0.5])


def test_novelty_ranking_is_hand_checked_on_a_small_archive() -> None:
    recipe_archive = archive.RecipeArchive()
    recipe_archive.add_recipe([1.0, 0.0, 0.0], parent_hashes=[], reward_metric="sel_acc", reward=0.5)
    candidates = [[0.0, 1.0, 0.0], [0.5, 0.5, 0.0], [1.0, 0.0, 0.0]]
    # L1 to [1, 0, 0]: [0, 1, 0] -> 2.0; [0.5, 0.5, 0] -> 1.0; [1, 0, 0] -> 0.0 (a duplicate of the archive).
    ranked = archive.rank_candidates_by_novelty(recipe_archive, candidates)
    assert [row[0] for row in ranked] == pytest.approx([2.0, 1.0, 0.0])
    assert ranked[0][2] == (0.0, 1.0, 0.0)
    assert ranked[-1][2] == (1.0, 0.0, 0.0)


def test_propose_next_recipe_applies_the_novelty_floor_before_the_fit() -> None:
    points = _simplex_points(40, 3, seed=13)
    recipe_archive = _archive_from_points(points, -_scheffe_loss(points))
    fit = archive.fit_quadratic_on_archive(recipe_archive, ridge_lambda=1e-10)
    candidates = _simplex_points(60, 3, seed=14).tolist()
    novelties = sorted(recipe_archive.novelty_distance(c) for c in candidates)
    floor = novelties[len(novelties) // 2]  # median: about half the candidates are eligible
    proposal = archive.propose_next_recipe(recipe_archive, candidates, fit=fit, novelty_floor=floor)
    assert proposal.novelty_distance >= floor
    assert proposal.label == "selection_only_candidate_requires_hypothesis_and_gate"
    eligible = [c for c in candidates if recipe_archive.novelty_distance(c) >= floor]
    ineligible = [c for c in candidates if recipe_archive.novelty_distance(c) < floor]
    assert 0 < len(eligible) < len(candidates) and ineligible
    # The archive canonicalizes candidates to 12 decimals (the content-hash rule), so compare at 1e-9.
    assert proposal.predicted_loss == pytest.approx(min(fit.prediction_at(c) for c in eligible), abs=1e-9)


def test_propose_next_recipe_refuses_when_no_candidate_clears_the_floor() -> None:
    recipe_archive = archive.RecipeArchive()
    recipe_archive.add_recipe([1.0, 0.0, 0.0], parent_hashes=[], reward_metric="sel_acc", reward=0.5)
    points = _simplex_points(40, 3, seed=15)
    fit = archive.fit_quadratic_on_archive(_archive_from_points(points, -_scheffe_loss(points)), ridge_lambda=1e-10)
    with pytest.raises(ValueError, match="no candidate reaches the novelty floor"):
        archive.propose_next_recipe(recipe_archive, [[1.0, 0.0, 0.0]], fit=fit, novelty_floor=0.1)


def test_propose_next_recipe_refuses_insufficient_fit_and_requires_a_declared_floor() -> None:
    points = _simplex_points(4, 3, seed=16)
    recipe_archive = _archive_from_points(points, -_scheffe_loss(points))
    weak_fit = archive.fit_quadratic_on_archive(recipe_archive, ridge_lambda=1e-6)
    with pytest.raises(ValueError, match="insufficient evidence"):
        archive.propose_next_recipe(recipe_archive, [[0.2, 0.3, 0.5]], fit=weak_fit, novelty_floor=0.0)
    with pytest.raises(TypeError):
        archive.propose_next_recipe(recipe_archive, [[0.2, 0.3, 0.5]], fit=weak_fit)  # no default floor


# ----------------------------------------------------------------------------------------------------------------------
# F92 branch alignment: one exact value beyond the wave-2 cases
# ----------------------------------------------------------------------------------------------------------------------


def test_global_cosine_of_two_small_vectors_is_the_hand_value() -> None:
    # dot([3, 4], [4, 3]) = 24; norms 5 and 5; cosine = 24 / 25 = 0.96
    report = alignment.align_branches({"w": torch.tensor([3.0, 4.0])}, {"w": torch.tensor([4.0, 3.0])},
                                      frozen_shifts_a={}, frozen_shifts_b={})
    assert report.global_cosine == pytest.approx(0.96, abs=1e-12)
    assert report.soup_ready is False


# ----------------------------------------------------------------------------------------------------------------------
# F93 early 0.5x / late 1.0x arm
# ----------------------------------------------------------------------------------------------------------------------


class _LayeredModel(nn.Module):
    def __init__(self, layer_count: int) -> None:
        super().__init__()
        self.token_embedding = nn.Embedding(5, 4)
        self.sequence_mixers = nn.ModuleList(nn.Linear(4, 4) for _ in range(layer_count))
        self.mlps = nn.ModuleList(nn.Linear(4, 4) for _ in range(layer_count))
        self.final_norm = nn.LayerNorm(4)


def test_early_late_arm_puts_declared_early_layers_at_half_rate_and_the_rest_at_full_rate() -> None:
    model = _LayeredModel(layer_count=3)
    arm = tiers.early_late_layer_tiers(1e-3, early_layer_indices=[0])
    assignment = tiers.assign_parameters_to_tiers(model, list(arm), frequency_corpus=tiers.DECLARED_POSITION_CORPUS)
    early, late = arm[0].name, arm[1].name
    assert arm[0].learning_rate == pytest.approx(5e-4)
    assert arm[1].learning_rate == pytest.approx(1e-3)
    assert assignment["sequence_mixers.0.weight"] == early
    assert assignment["mlps.0.bias"] == early
    assert assignment["sequence_mixers.1.weight"] == late
    assert assignment["mlps.2.weight"] == late
    assert assignment["token_embedding.weight"] == late
    assert assignment["final_norm.weight"] == late


def test_early_index_does_not_match_a_longer_layer_number() -> None:
    model = _LayeredModel(layer_count=11)
    arm = tiers.early_late_layer_tiers(1e-3, early_layer_indices=[1])
    assignment = tiers.assign_parameters_to_tiers(model, list(arm), frequency_corpus=tiers.DECLARED_POSITION_CORPUS)
    assert assignment["sequence_mixers.1.weight"] == arm[0].name
    assert assignment["sequence_mixers.10.weight"] == arm[1].name


def test_early_late_arm_puts_every_trainable_parameter_in_exactly_one_group() -> None:
    model = _LayeredModel(layer_count=3)
    arm = tiers.early_late_layer_tiers(1e-3, early_layer_indices=[0, 2])
    assignment = tiers.assign_parameters_to_tiers(model, list(arm), frequency_corpus=tiers.DECLARED_POSITION_CORPUS)
    groups = tiers.build_optimizer_param_groups(model, list(arm), assignment)
    grouped_ids = [id(parameter) for group in groups for parameter in group["params"]]
    assert len(grouped_ids) == len(set(grouped_ids)) == sum(1 for p in model.parameters() if p.requires_grad)


@pytest.mark.parametrize("early_indices, base_rate", [([], 1e-3), ([0], 0.0), ([-1], 1e-3)])
def test_early_late_arm_refuses_an_empty_early_set_a_nonpositive_rate_or_a_negative_index(
        early_indices: list[int], base_rate: float) -> None:
    with pytest.raises(ValueError):
        tiers.early_late_layer_tiers(base_rate, early_layer_indices=early_indices)


def test_declared_position_corpus_is_not_a_protected_split() -> None:
    assert tiers.DECLARED_POSITION_CORPUS not in tiers.PROTECTED_CORPORA
    assert tiers.EARLY_TO_LATE_ARM_LABEL == "per_layer_lr_tiers_early_0.5x_late_1.0x"
