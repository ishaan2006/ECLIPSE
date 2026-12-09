"""Recipe archive (F91 / R91) [host].

A recipe is a mixture vector on the simplex with lineage and one reward. Recipes are immutable and keyed by content:
the key is the SHA-256 of the mixture rounded to 12 decimals, so identical recipes deduplicate. Novelty is the minimum
L1 distance (range 0 to 2) to any archived recipe. PUCT scores use the declared formula and refuse to compare rewards
recorded under different metrics. Archive entries are selection-only candidates until a hypothesis and gate check them.

Rewards are higher-is-better. Only rewards measured on the selection split may enter the archive (the probe split and
final_eval are read-only for selection, per the F52 guard). The quadratic fit (F90) regresses the negated reward, so
minimizing the fitted surface maximizes the archived reward. Proposals (`propose_next_recipe`) apply a novelty floor
first and then the fit, following plan 02: prefer recipes far from existing ones, then the quadratic prediction.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Sequence
from dataclasses import dataclass, field

from tools.ffn_observatory.research.quadratic_mixture_fit import (
    MixtureFit,
    check_on_simplex,
    fit_quadratic_mixture,
)

CONTENT_DECIMALS = 12
SELECTION_SPLIT = "selection"
PROPOSAL_LABEL = "selection_only_candidate_requires_hypothesis_and_gate"


@dataclass(frozen=True)
class Recipe:
    content_hash: str
    mixture: tuple[float, ...]
    parent_hashes: tuple[str, ...]
    reward_metric: str
    reward: float
    reward_split: str = SELECTION_SPLIT


@dataclass(frozen=True)
class RecipeProposal:
    mixture: tuple[float, ...]
    novelty_distance: float
    predicted_loss: float
    label: str = PROPOSAL_LABEL


def _canonical_mixture(mixture: Sequence[float]) -> tuple[float, ...]:
    check_on_simplex(mixture, len(mixture))
    return tuple(round(float(value), CONTENT_DECIMALS) + 0.0 for value in mixture)


def _content_hash(canonical: tuple[float, ...]) -> str:
    return hashlib.sha256(json.dumps(list(canonical)).encode("utf-8")).hexdigest()


def puct_score(*, mean_reward: float, prior: float, visits: int, total_visits: int,
               exploration_coefficient: float) -> float:
    """mean_reward + c * prior * sqrt(total_visits) / (1 + visits)."""
    if visits < 0 or total_visits < 0:
        raise ValueError("visit counts must be non-negative")
    return mean_reward + exploration_coefficient * prior * math.sqrt(total_visits) / (1 + visits)


@dataclass
class RecipeArchive:
    recipes: dict[str, Recipe] = field(default_factory=dict)
    duplicate_attempts: int = 0

    def _mixture_length(self) -> int | None:
        for recipe in self.recipes.values():
            return len(recipe.mixture)
        return None

    def add_recipe(self, mixture: Sequence[float], *, parent_hashes: Sequence[str], reward_metric: str,
                   reward: float, reward_split: str = SELECTION_SPLIT) -> str:
        if reward_split != SELECTION_SPLIT:
            raise ValueError(f"reward measured on split {reward_split!r} cannot enter the recipe archive; "
                             f"only {SELECTION_SPLIT!r} rewards may be archived (F52 split guard)")
        canonical = _canonical_mixture(mixture)
        if self._mixture_length() not in (None, len(canonical)):
            raise ValueError(f"mixture has {len(canonical)} coordinates but the archive holds "
                             f"{self._mixture_length()}-coordinate recipes")
        content_hash = _content_hash(canonical)
        if content_hash in self.recipes:
            self.duplicate_attempts += 1
            return content_hash
        self.recipes[content_hash] = Recipe(content_hash=content_hash, mixture=canonical,
                                            parent_hashes=tuple(parent_hashes), reward_metric=reward_metric,
                                            reward=float(reward), reward_split=reward_split)
        return content_hash

    def novelty_distance(self, mixture: Sequence[float]) -> float:
        """Minimum L1 distance from mixture to an archived recipe. An empty archive is infinitely novel."""
        canonical = _canonical_mixture(mixture)
        if not self.recipes:
            return math.inf
        if self._mixture_length() != len(canonical):
            raise ValueError(f"candidate has {len(canonical)} coordinates but the archive holds "
                             f"{self._mixture_length()}-coordinate recipes")
        return min(sum(abs(a - b) for a, b in zip(canonical, recipe.mixture)) for recipe in self.recipes.values())

    def reward_metric_for_comparison(self) -> str:
        """The single reward metric shared by every archived recipe. Mixed metrics are refused."""
        metrics = {recipe.reward_metric for recipe in self.recipes.values()}
        if len(metrics) > 1:
            raise ValueError(f"archive mixes reward metrics {sorted(metrics)}; they cannot be compared")
        if not metrics:
            raise ValueError("archive is empty")
        return metrics.pop()


def fit_quadratic_on_archive(recipe_archive: RecipeArchive, *, ridge_lambda: float) -> MixtureFit:
    """F90 on the whole archive: regress the negated reward on the mixtures. Refuses mixed reward metrics."""
    recipe_archive.reward_metric_for_comparison()
    recipes = list(recipe_archive.recipes.values())
    if not recipes:
        raise ValueError("archive is empty: there is nothing to fit")
    return fit_quadratic_mixture([recipe.mixture for recipe in recipes], [-recipe.reward for recipe in recipes],
                                 ridge_lambda=ridge_lambda)


def rank_candidates_by_novelty(recipe_archive: RecipeArchive,
                               candidate_mixtures: Sequence[Sequence[float]]) -> list[tuple[float, str, tuple[float, ...]]]:
    """(novelty, content hash, mixture) per candidate, most novel first. Ties break on the content hash."""
    ranked = []
    for candidate in candidate_mixtures:
        canonical = _canonical_mixture(candidate)
        ranked.append((recipe_archive.novelty_distance(canonical), _content_hash(canonical), canonical))
    ranked.sort(key=lambda row: (-row[0], row[1]))
    return ranked


def propose_next_recipe(recipe_archive: RecipeArchive, candidate_mixtures: Sequence[Sequence[float]], *,
                        fit: MixtureFit, novelty_floor: float) -> RecipeProposal:
    """Keep candidates at or above the declared novelty floor, then pick the lowest fitted loss among them.

    The floor has no default: the caller must declare it. Refuses when the fit has insufficient evidence, when no
    candidate clears the floor, or when the archive is empty. The proposal is a prediction, not a result.
    """
    if novelty_floor < 0.0:
        raise ValueError(f"novelty_floor must be non-negative, got {novelty_floor}")
    if fit.status != "ok":
        raise ValueError("insufficient evidence: the quadratic fit cannot rank candidates")
    if not recipe_archive.recipes:
        raise ValueError("archive is empty: novelty and the fit have no reference recipes")
    novel = [row for row in rank_candidates_by_novelty(recipe_archive, candidate_mixtures)
             if row[0] >= novelty_floor]
    if not novel:
        raise ValueError(f"no candidate reaches the novelty floor {novelty_floor}")
    scored = sorted(((fit.prediction_at(mixture), novelty, content_hash, mixture)
                     for novelty, content_hash, mixture in novel), key=lambda row: (row[0], -row[1], row[2]))
    predicted_loss, novelty, _, mixture = scored[0]
    return RecipeProposal(mixture=mixture, novelty_distance=novelty, predicted_loss=predicted_loss)
