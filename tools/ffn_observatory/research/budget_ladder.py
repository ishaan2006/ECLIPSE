"""F67 / R67 budget ladder runner (the E045 tool): outcome and cost across predeclared settings of one knob [host].

A spec declares one knob with at least three distinct settings and exactly one exact no-op setting (the baseline).
Outcomes are accuracy fractions with repeated measurements per setting; they are reported as means with a normal-approximate
95% noise half-width (1.96 * sample standard deviation / sqrt(n)), in fractions and in percentage points for jumps.

A flag marks an adjacent jump for inspection when it is at least the configured effect threshold and larger than the
combined noise half-width. A flag is not a verdict: there is no monotonicity assumption and no run is called invalid.
"""

from __future__ import annotations

import itertools
import math
from typing import Any

MINIMUM_NUMBER_OF_SETTINGS = 3
MINIMUM_REPEATS_PER_SETTING = 2
NOISE_Z_VALUE_95_PERCENT = 1.96
FLAG_NOTE = "flag marks an adjacent jump for inspection, not a verdict"


def validate_budget_ladder_spec(spec: dict[str, Any]) -> list[dict[str, Any]]:
    settings = spec.get("settings")
    if not isinstance(settings, list):
        raise TypeError("budget ladder spec needs a 'settings' list")
    if len(settings) < MINIMUM_NUMBER_OF_SETTINGS:
        raise ValueError(f"budget ladder needs at least three settings, got {len(settings)}")
    number_of_noop_settings = sum(1 for setting in settings if setting.get("is_noop") is True)
    if number_of_noop_settings == 0:
        raise ValueError("budget ladder is missing the exact no-op setting (is_noop: true)")
    if number_of_noop_settings > 1:
        raise ValueError(f"budget ladder has {number_of_noop_settings} no-op settings; exactly one is allowed")
    setting_identifiers = [setting.get("setting_id") for setting in settings]
    if len(set(setting_identifiers)) != len(setting_identifiers):
        raise ValueError("budget ladder setting_id values must be unique")
    values = [setting.get("value") for setting in settings]
    for value in values:
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f"budget ladder setting value must be a finite number, got {value!r}")
    if len(set(values)) != len(values):
        raise ValueError("budget ladder setting values must be distinct")
    return sorted(settings, key=lambda setting: setting["value"])


def _mean_and_noise_half_width(outcomes: list[float]) -> tuple[float, float]:
    number_of_repeats = len(outcomes)
    if number_of_repeats < MINIMUM_REPEATS_PER_SETTING:
        raise ValueError(f"each setting needs at least {MINIMUM_REPEATS_PER_SETTING} repeats, got {number_of_repeats}")
    mean = sum(outcomes) / number_of_repeats
    variance = sum((outcome - mean) ** 2 for outcome in outcomes) / (number_of_repeats - 1)
    return mean, NOISE_Z_VALUE_95_PERCENT * math.sqrt(variance) / math.sqrt(number_of_repeats)


def summarize_budget_ladder(
    spec: dict[str, Any],
    measurements: dict[str, list[float]],
    *,
    effect_threshold_points: float,
) -> dict[str, Any]:
    if effect_threshold_points < 0:
        raise ValueError(f"effect_threshold_points must be non-negative, got {effect_threshold_points}")
    ordered_settings = validate_budget_ladder_spec(spec)
    declared_identifiers = {setting["setting_id"] for setting in ordered_settings}
    if set(measurements) != declared_identifiers:
        raise ValueError(
            f"measurements must cover exactly the declared settings: missing {sorted(declared_identifiers - set(measurements))}, "
            f"unexpected {sorted(set(measurements) - declared_identifiers)}"
        )

    summarized_settings = []
    for setting in ordered_settings:
        mean, half_width = _mean_and_noise_half_width(list(measurements[setting["setting_id"]]))
        summarized_settings.append(
            {
                "setting_id": setting["setting_id"],
                "value": setting["value"],
                "is_noop": setting.get("is_noop") is True,
                "resource_cost": setting.get("resource_cost"),
                "mean": mean,
                "noise_half_width_95_fraction": half_width,
                "repeats": len(measurements[setting["setting_id"]]),
            }
        )

    adjacent_jump_flags = []
    for lower, upper in itertools.pairwise(summarized_settings):
        delta_points = 100.0 * (upper["mean"] - lower["mean"])
        combined_half_width_points = 100.0 * math.hypot(
            lower["noise_half_width_95_fraction"], upper["noise_half_width_95_fraction"]
        )
        flagged = abs(delta_points) >= effect_threshold_points and abs(delta_points) > combined_half_width_points
        adjacent_jump_flags.append(
            {
                "from_setting_id": lower["setting_id"],
                "to_setting_id": upper["setting_id"],
                "delta_points": delta_points,
                "combined_noise_half_width_points": combined_half_width_points,
                "threshold_points": effect_threshold_points,
                "flagged": flagged,
                "note": FLAG_NOTE,
            }
        )

    noop_setting = next(setting for setting in summarized_settings if setting["is_noop"])
    return {
        "knob_name": spec.get("knob_name"),
        "noop_setting_id": noop_setting["setting_id"],
        "noop_mean": noop_setting["mean"],
        "settings": summarized_settings,
        "adjacent_jump_flags": adjacent_jump_flags,
        "measurement_label": "[host]",
    }
