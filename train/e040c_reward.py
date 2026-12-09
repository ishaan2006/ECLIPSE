"""E040c rollout reward and random-expert draws (host-only helpers, no model run).

Reward: 1 - Levenshtein(student expression, gold expression) / max(len(student), len(gold)).
The normalisation is the plan's own choice; two empty expressions are defined as identical (reward 1.0).

Random expert: per layer, with probability p the student uses a uniformly drawn expert instead of its routed one.
The draw returns None for "keep the routed expert" and an expert index otherwise.
"""

from __future__ import annotations

import random

DEFAULT_PROBABILITY_OF_RANDOM_EXPERT = 0.1


def levenshtein_edit_distance(first_text: str, second_text: str) -> int:
    """Classic two-row dynamic programme over characters; insertions, deletions and substitutions cost 1."""
    if not isinstance(first_text, str) or not isinstance(second_text, str):
        raise TypeError("levenshtein_edit_distance expects two strings")
    previous_row_distances = list(range(len(second_text) + 1))
    for first_index, first_character in enumerate(first_text, start=1):
        current_row_distances = [first_index]
        for second_index, second_character in enumerate(second_text, start=1):
            substitution_cost = 0 if first_character == second_character else 1
            current_row_distances.append(
                min(
                    previous_row_distances[second_index] + 1,
                    current_row_distances[second_index - 1] + 1,
                    previous_row_distances[second_index - 1] + substitution_cost,
                )
            )
        previous_row_distances = current_row_distances
    return previous_row_distances[-1]


def edit_distance_reward(student_expression: str, gold_expression: str) -> float:
    """Return 1 - distance / max(length) in [0, 1]; both empty gives 1.0 explicitly."""
    if not isinstance(student_expression, str) or not isinstance(gold_expression, str):
        raise TypeError("edit_distance_reward expects two strings")
    longest_length = max(len(student_expression), len(gold_expression))
    if longest_length == 0:
        return 1.0
    return 1.0 - levenshtein_edit_distance(student_expression, gold_expression) / longest_length


def choose_random_expert_per_layer(
    number_of_layers: int,
    number_of_experts: int,
    probability_of_random_expert: float,
    seed: int,
) -> list[int | None]:
    """Per layer: None keeps the routed expert; an int is a uniformly drawn expert index (seeded, reproducible)."""
    if number_of_layers < 1:
        raise ValueError(f"number_of_layers must be at least 1, got {number_of_layers}")
    if number_of_experts < 1:
        raise ValueError(f"number_of_experts must be at least 1, got {number_of_experts}")
    if not 0.0 <= probability_of_random_expert <= 1.0:
        raise ValueError(f"probability_of_random_expert must be in [0, 1], got {probability_of_random_expert}")
    generator = random.Random(seed)
    choices: list[int | None] = []
    for _ in range(number_of_layers):
        use_random_expert = generator.random() < probability_of_random_expert
        if use_random_expert:
            choices.append(generator.randrange(number_of_experts))
        else:
            choices.append(None)
    return choices
