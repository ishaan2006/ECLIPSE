"""O40 noise floor: within-seed repeat variance vs between-seed variance, with a paired bootstrap interval. [host]

Read-only. Input: per-row correctness for several seeds, each seed with two or more repeats of the same
evaluation (for example repeated decodes of one checkpoint). Rows must be the same rows in every replicate.

- within_seed_repeat_variance: for each seed, the sample variance (ddof=1) of its repeat accuracies, averaged
  over seeds. This is the noise a single seed shows when it is simply run again.
- between_seed_variance: the sample variance (ddof=1) of the per-seed mean accuracies. This is the noise
  from changing the seed.
- paired bootstrap: rows are resampled with replacement, the same resampled rows for every replicate, so row
  difficulty is held fixed. The 95% percentile interval is for the mean accuracy.

A gain is only treated as above the noise floor when it is larger than these numbers; this tool reports them and
does not make the decision.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np

BOOTSTRAP_CONFIDENCE_PERCENT = 95.0
ALLOWED_SPLITS = frozenset({"development", "selection", "dev"})
PROTECTED_SPLITS = frozenset({"probe", "final_eval", "test", "protected", "final"})


def _validate_replicates(replicates: Mapping[str, Sequence[Sequence[bool]]]) -> int:
    """Check the shape of the input and return the number of rows. Raises ValueError on any problem."""
    for seed_name, repeats in replicates.items():
        if len(repeats) < 2:
            raise ValueError(f"seed {seed_name!r} has {len(repeats)} repeat(s); variance needs at least two repeats")
    if len(replicates) < 2:
        raise ValueError(f"between-seed variance needs at least two seeds, got {len(replicates)}")
    row_counts = {len(row_values) for repeats in replicates.values() for row_values in repeats}
    if len(row_counts) != 1:
        raise ValueError(f"every repeat must have the same number of rows, got row counts {sorted(row_counts)}")
    number_of_rows = row_counts.pop()
    if number_of_rows == 0:
        raise ValueError("no rows to summarize")
    for repeats in replicates.values():
        for row_values in repeats:
            for value in row_values:
                if not isinstance(value, (bool, np.bool_)):
                    raise TypeError(
                        f"correctness values must be booleans, got {value!r} (unscored rows are not allowed)"
                    )
    return number_of_rows


def summarize_noise_floor(
    replicates: Mapping[str, Sequence[Sequence[bool]]],
    bootstrap_resamples: int = 1000,
    bootstrap_seed: int = 0,
    split: str = "selection",
    split_role: str | None = None,
) -> dict:
    """Return the noise-floor report for `replicates`: {seed_name: [repeat_1_row_bools, repeat_2_row_bools, ...]}."""
    effective_split = split_role if split_role is not None else split
    if effective_split in PROTECTED_SPLITS or effective_split not in ALLOWED_SPLITS:
        raise ValueError(
            f"split {effective_split!r} is not allowed: noise floor tool permits development/selection data only (F52 guard)"
        )
    number_of_rows = _validate_replicates(replicates)
    if bootstrap_resamples < 1:
        raise ValueError(f"bootstrap_resamples must be at least 1, got {bootstrap_resamples}")

    correct = {
        seed_name: np.array([[bool(value) for value in row_values] for row_values in repeats], dtype=np.float64)
        for seed_name, repeats in replicates.items()
    }
    repeat_accuracies_by_seed = {seed_name: matrix.mean(axis=1) for seed_name, matrix in correct.items()}
    seed_mean_accuracies = np.array([accuracies.mean() for accuracies in repeat_accuracies_by_seed.values()])
    within_seed_variances = np.array([
        0.0 if np.all(accuracies == accuracies[0]) else float(np.var(accuracies, ddof=1))
        for accuracies in repeat_accuracies_by_seed.values()
    ])
    within_seed_repeat_variance = float(within_seed_variances.mean())
    if abs(within_seed_repeat_variance) < 1e-15:
        within_seed_repeat_variance = 0.0
    between_seed_variance = float(np.var(seed_mean_accuracies, ddof=1))
    if abs(between_seed_variance) < 1e-15:
        between_seed_variance = 0.0

    # Per-row accuracy averaged over seeds and repeats. Its mean equals the mean of the seed means when every seed
    # has the same number of repeats, which is what the report uses as the point estimate.
    per_row_accuracy = np.mean([matrix.mean(axis=0) for matrix in correct.values()], axis=0)
    rng = np.random.default_rng(bootstrap_seed)
    resampled_row_indices = rng.integers(0, number_of_rows, size=(bootstrap_resamples, number_of_rows))
    bootstrap_means = per_row_accuracy[resampled_row_indices].mean(axis=1)
    tail_percent = (100.0 - BOOTSTRAP_CONFIDENCE_PERCENT) / 2.0
    low, high = np.percentile(bootstrap_means, [tail_percent, 100.0 - tail_percent])

    return {
        "label": "[host]",
        "split": effective_split,
        "split_role": effective_split,
        "interval_method": "paired_bootstrap_percentile_95",
        "number_of_seeds": len(replicates),
        "number_of_rows": number_of_rows,
        "repeats_per_seed": {seed_name: int(matrix.shape[0]) for seed_name, matrix in correct.items()},
        "mean_accuracy": float(seed_mean_accuracies.mean()),
        "within_seed_repeat_variance": within_seed_repeat_variance,
        "within_seed_repeat_sd": float(np.sqrt(within_seed_repeat_variance)),
        "between_seed_variance": between_seed_variance,
        "between_seed_sd": float(np.sqrt(between_seed_variance)),
        "paired_bootstrap_95_interval": [float(low), float(high)],
        "bootstrap_resamples": bootstrap_resamples,
        "bootstrap_seed": bootstrap_seed,
        "assumptions": [
            "Within-seed repeat variance is the sample variance (ddof=1) of repeat accuracies averaged over seeds.",
            "Between-seed variance is the sample variance (ddof=1) of the per-seed mean accuracies.",
            "Paired row bootstrap draws identical row resamples across all replicates, preserving row difficulty.",
            "Zero observed repeat variance indicates identical deterministic repeats in the sample; it does not claim universal certainty.",
            "Permits development or selection data only; protected evaluation splits (probe, final_eval) are refused.",
        ],
    }
