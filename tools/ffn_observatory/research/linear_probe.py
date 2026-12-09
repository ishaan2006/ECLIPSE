"""D1 linear probe: is a label (copied prompt-number index, or digit index) linearly readable from saved hidden activations? [host]

Method, in order:
1. Held-out split by template family: whole families go to test, never split across folds.
2. Regularization is chosen on development data only: families other than the held-out ones are split into a fit part
   and a selection part, and each value of the fixed grid is scored on the selection part.
3. The final probe is refit on all development rows with the chosen regularization and scored once on held-out rows.
4. Shuffled-label control: the same probe, with the same regularization, is fit on development labels permuted at random
   and scored on the true held-out labels. It has the same capacity as the real probe.

Model: multinomial logistic regression, full-batch gradient descent in numpy (no sklearn in this environment).
Features are standardized with development statistics only. Labels are non-negative integers.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

DEFAULT_REGULARIZATION_GRID = (1e-3, 1e-2, 1e-1, 1.0)
DEFAULT_ITERATIONS = 400
DEFAULT_LEARNING_RATE = 0.5
_MINIMUM_STANDARD_DEVIATION = 1e-12


@dataclass(frozen=True)
class SoftmaxProbe:
    feature_mean: np.ndarray
    feature_scale: np.ndarray
    weights: np.ndarray
    bias: np.ndarray

    def predict_labels(self, features: np.ndarray) -> np.ndarray:
        standardized = (features - self.feature_mean) / self.feature_scale
        return np.argmax(standardized @ self.weights + self.bias, axis=1)


def _validate_probe_inputs(features, labels, template_families, number_of_held_out_families: int):
    features = np.asarray(features, dtype=np.float64)
    labels = np.asarray(labels)
    families = np.asarray(template_families)
    if features.ndim != 2 or features.shape[0] == 0:
        raise ValueError(f"features must be a non-empty 2-D array, got shape {features.shape}")
    if labels.ndim != 1 or families.ndim != 1:
        raise ValueError("labels and template_families must be 1-D")
    if not (len(labels) == len(families) == features.shape[0]):
        raise ValueError(
            f"length mismatch: features {features.shape[0]}, labels {len(labels)}, families {len(families)}"
        )
    if not np.all(np.isfinite(features)):
        raise ValueError("features contain non-finite values")
    if not np.issubdtype(labels.dtype, np.integer) or labels.min() < 0:
        raise ValueError("labels must be non-negative integers")
    number_of_families = len(np.unique(families))
    if number_of_held_out_families < 1 or number_of_families < number_of_held_out_families + 2:
        raise ValueError(
            f"need at least {number_of_held_out_families + 2} template families for a held-out split and a "
            f"selection split, got {number_of_families}"
        )
    return features, labels, families


def fit_softmax_probe(
    features: np.ndarray,
    labels: np.ndarray,
    number_of_classes: int,
    *,
    l2_strength: float,
    iterations: int = DEFAULT_ITERATIONS,
    learning_rate: float = DEFAULT_LEARNING_RATE,
) -> SoftmaxProbe:
    if l2_strength < 0:
        raise ValueError(f"l2_strength must be non-negative, got {l2_strength}")
    feature_mean = features.mean(axis=0)
    feature_scale = features.std(axis=0)
    feature_scale[feature_scale < _MINIMUM_STANDARD_DEVIATION] = 1.0
    standardized = (features - feature_mean) / feature_scale
    one_hot_labels = np.eye(number_of_classes)[labels]
    weights = np.zeros((features.shape[1], number_of_classes))
    bias = np.zeros(number_of_classes)
    for _ in range(iterations):
        logits = standardized @ weights + bias
        logits -= logits.max(axis=1, keepdims=True)
        probabilities = np.exp(logits)
        probabilities /= probabilities.sum(axis=1, keepdims=True)
        logit_gradient = (probabilities - one_hot_labels) / len(labels)
        weights -= learning_rate * (standardized.T @ logit_gradient + l2_strength * weights)
        bias -= learning_rate * logit_gradient.sum(axis=0)
    return SoftmaxProbe(feature_mean=feature_mean, feature_scale=feature_scale, weights=weights, bias=bias)


def _accuracy(probe: SoftmaxProbe, features: np.ndarray, labels: np.ndarray) -> float:
    return float(np.mean(probe.predict_labels(features) == labels))


def _subsample_development_rows_per_family(families: np.ndarray, development_mask: np.ndarray, fraction: float,
                                           seed: int) -> np.ndarray:
    """Boolean mask keeping `fraction` of each development family's rows. Uses its own generator, so the family draw
    and the control shuffle of the main procedure are unchanged."""
    subsample_generator = np.random.default_rng([seed, 7919])
    kept = np.zeros(len(families), dtype=bool)
    for family in np.unique(families[development_mask]):
        family_indices = np.flatnonzero(development_mask & (families == family))
        keep_count = max(1, round(fraction * len(family_indices)))
        kept[subsample_generator.permutation(family_indices)[:keep_count]] = True
    return kept


def run_linear_probe_with_controls(
    features,
    labels,
    template_families,
    *,
    seed: int,
    number_of_held_out_families: int = 2,
    regularization_grid: tuple[float, ...] = DEFAULT_REGULARIZATION_GRID,
    iterations: int = DEFAULT_ITERATIONS,
    learning_rate: float = DEFAULT_LEARNING_RATE,
    development_row_fraction: float = 1.0,
) -> dict:
    """Run the probe and its shuffled-label control.

    development_row_fraction < 1 keeps only that fraction of the development rows of EACH development family (fixed
    seed, at least one row per family). Held-out families and held-out rows do not change with the fraction, so a
    learning curve compares the same test rows at different training sizes.
    """
    if not 0.0 < development_row_fraction <= 1.0:
        raise ValueError(f"development_row_fraction must be in (0, 1], got {development_row_fraction}")
    features, labels, families = _validate_probe_inputs(features, labels, template_families,
                                                        number_of_held_out_families)
    number_of_classes = int(labels.max()) + 1
    random_generator = np.random.default_rng(seed)

    unique_families = np.array(sorted(np.unique(families)))
    shuffled_families = random_generator.permutation(unique_families)
    held_out_families = sorted(shuffled_families[:number_of_held_out_families].tolist())
    development_families = shuffled_families[number_of_held_out_families:]
    number_of_selection_families = max(1, len(development_families) // 3)
    selection_families = development_families[:number_of_selection_families]
    fit_families = development_families[number_of_selection_families:]

    held_out_mask = np.isin(families, held_out_families)
    selection_mask = np.isin(families, selection_families)
    fit_mask = np.isin(families, fit_families)
    development_mask = ~held_out_mask
    if development_row_fraction < 1.0:
        kept_development_rows = _subsample_development_rows_per_family(families, development_mask,
                                                                       development_row_fraction, seed)
        development_mask = kept_development_rows
        fit_mask = fit_mask & kept_development_rows
        selection_mask = selection_mask & kept_development_rows
        if not fit_mask.any() or not selection_mask.any():
            raise ValueError("development_row_fraction leaves no fit or selection rows")

    regularization_scores = {}
    for l2_strength in regularization_grid:
        probe = fit_softmax_probe(features[fit_mask], labels[fit_mask], number_of_classes, l2_strength=l2_strength,
                                  iterations=iterations, learning_rate=learning_rate)
        regularization_scores[l2_strength] = _accuracy(probe, features[selection_mask], labels[selection_mask])
    selected_regularization = max(regularization_grid, key=lambda value: (regularization_scores[value], -value))

    final_probe = fit_softmax_probe(features[development_mask], labels[development_mask], number_of_classes,
                                    l2_strength=selected_regularization, iterations=iterations,
                                    learning_rate=learning_rate)
    held_out_accuracy = _accuracy(final_probe, features[held_out_mask], labels[held_out_mask])

    shuffled_development_labels = random_generator.permutation(labels[development_mask])
    control_probe = fit_softmax_probe(features[development_mask], shuffled_development_labels, number_of_classes,
                                      l2_strength=selected_regularization, iterations=iterations,
                                      learning_rate=learning_rate)
    control_accuracy = _accuracy(control_probe, features[held_out_mask], labels[held_out_mask])

    return {
        "held_out_accuracy": held_out_accuracy,
        "shuffled_label_control_accuracy": control_accuracy,
        "chance_accuracy": 1.0 / number_of_classes,
        "held_out_majority_class_rate": float(np.bincount(labels[held_out_mask]).max() / held_out_mask.sum()),
        "selected_regularization": selected_regularization,
        "regularization_selection_accuracy": {str(k): v for k, v in regularization_scores.items()},
        "held_out_families": held_out_families,
        "development_families": sorted(development_families.tolist()),
        "selection_families": sorted(selection_families.tolist()),
        "held_out_rows": int(held_out_mask.sum()),
        "development_rows": int(development_mask.sum()),
        "development_row_fraction": development_row_fraction,
        "seed": seed,
        "measurement_label": "[host]",
    }
