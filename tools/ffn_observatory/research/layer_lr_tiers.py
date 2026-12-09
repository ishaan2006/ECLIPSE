"""Per-layer learning-rate tier configurator (F93 / R93) [host].

Each tier names a regex (fullmatch on the parameter name) and a learning rate. Every trainable parameter must match
exactly one tier: no unassigned and no doubly assigned parameters. Frozen parameters are excluded. The frequency
corpus that justifies the tiers must be a declared non-protected corpus, so held-out splits cannot set the tiers.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

import torch

PROTECTED_CORPORA = frozenset({"final_eval", "probe", "selection"})

# E043 frequency-tier arm [paper: 12, adapted by me]. "Frequency" here is the declared layer position, not a measured
# usage statistic, so the corpus label names that declaration and touches no split.
DECLARED_POSITION_CORPUS = "declared_layer_position"
EARLY_TO_LATE_ARM_LABEL = "per_layer_lr_tiers_early_0.5x_late_1.0x"
EARLY_LAYER_LEARNING_RATE_MULTIPLIER = 0.5
DEFAULT_PER_LAYER_MODULE_NAMES = ("sequence_mixers", "mlps", "layer_embeddings")


class TierAssignmentError(ValueError):
    """A trainable parameter has zero or several matching tiers."""


class ProtectedFrequencyCorpusError(PermissionError):
    """Held-out or protected split statistics were used to define learning-rate tiers."""


@dataclass(frozen=True)
class LearningRateTier:
    name: str
    learning_rate: float
    name_pattern: str

    def __post_init__(self) -> None:
        if self.learning_rate <= 0.0:
            raise ValueError(f"tier {self.name} learning rate must be positive, got {self.learning_rate}")
        re.compile(self.name_pattern)


def assign_parameters_to_tiers(model: torch.nn.Module, tiers: Sequence[LearningRateTier], *,
                               frequency_corpus: str) -> dict[str, str]:
    """Map each trainable parameter name to its single tier name."""
    if frequency_corpus in PROTECTED_CORPORA:
        raise ProtectedFrequencyCorpusError(f"corpus {frequency_corpus!r} is protected and cannot define tiers")
    tier_names = [tier.name for tier in tiers]
    if len(set(tier_names)) != len(tier_names):
        raise TierAssignmentError(f"tier names must be unique: {tier_names}")
    assignment: dict[str, str] = {}
    for parameter_name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        matching = [tier.name for tier in tiers if re.fullmatch(tier.name_pattern, parameter_name)]
        if len(matching) != 1:
            raise TierAssignmentError(f"parameter {parameter_name} matches {len(matching)} tiers: {matching}")
        assignment[parameter_name] = matching[0]
    return assignment


def build_optimizer_param_groups(model: torch.nn.Module, tiers: Sequence[LearningRateTier],
                                 assignment: dict[str, str]) -> list[dict]:
    """One optimizer group per tier that has parameters. Each trainable parameter object appears once."""
    parameters_by_name = dict(model.named_parameters())
    groups = []
    for tier in tiers:
        members = [parameters_by_name[name] for name, tier_name in assignment.items() if tier_name == tier.name]
        if members:
            groups.append({"params": members, "lr": tier.learning_rate, "learning_rate_tier": tier.name})
    return groups


def early_late_layer_tiers(base_learning_rate: float, *, early_layer_indices: Sequence[int],
                           per_layer_module_names: Sequence[str] = DEFAULT_PER_LAYER_MODULE_NAMES,
                           ) -> tuple[LearningRateTier, LearningRateTier]:
    """The E043 arm: early declared layers at 0.5x the base rate, all other parameters at 1.0x.

    The late tier is a negative lookahead over the early pattern, so every parameter matches exactly one tier. Non-layer
    parameters (for example the token embedding) belong to the late tier. The early indices are declared by the caller;
    no index is inferred from data.
    """
    if base_learning_rate <= 0.0:
        raise ValueError(f"base learning rate must be positive, got {base_learning_rate}")
    indices = sorted(set(early_layer_indices))
    if not indices:
        raise ValueError("the early tier needs at least one declared layer index")
    if any(index < 0 for index in indices):
        raise ValueError(f"layer indices must be non-negative, got {indices}")
    if not per_layer_module_names:
        raise ValueError("at least one per-layer module name is required")
    layer_prefix = "(?:" + "|".join(re.escape(name) for name in per_layer_module_names) + r")\."
    early_index_alternation = "(?:" + "|".join(str(index) for index in indices) + r")\."
    early_pattern = layer_prefix + early_index_alternation + ".*"
    return (
        LearningRateTier(name="early_layers", learning_rate=base_learning_rate * EARLY_LAYER_LEARNING_RATE_MULTIPLIER,
                         name_pattern=early_pattern),
        LearningRateTier(name="late_layers_and_non_layer_parameters", learning_rate=base_learning_rate,
                         name_pattern="(?!" + early_pattern + ").*"),
    )


def preview_effective_learning_rates(assignment: dict[str, str], tiers: Sequence[LearningRateTier]) -> list[dict]:
    rate_by_tier = {tier.name: tier.learning_rate for tier in tiers}
    return [{"parameter_name": name, "tier": tier_name, "learning_rate": rate_by_tier[tier_name]}
            for name, tier_name in sorted(assignment.items())]
