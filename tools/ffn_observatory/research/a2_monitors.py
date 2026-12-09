"""F104: evaluate the four A2 monitors from the unified plan.

Every monitor returns tripped True, False, or None. None means unknown: a required input was missing, not a number,
a boolean, or non-finite (NaN or infinity for losses/rates). Unknown is never reported as healthy. A real 0 counts as
a measured value; a missing key does not. Each result also names its baseline, threshold, window and the input values
it was judged on (evidence), so a trip can be checked by hand.
"""

from __future__ import annotations

import math
from collections.abc import Mapping

NO_REGRESSION_LIMITS = {"loss_45tok": 3.858, "loss_story": 4.239}
OVERFIT_PROBE_DROP_POINTS = -2.0
FALLBACK_RATE_LIMIT = 0.05
STAGNATION_RUN_LIMIT = 5


def _measured_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _measured_count(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _unknown_inputs(checks: list[tuple[str, object, bool]]) -> list[str]:
    """Names of inputs that are absent or malformed (checks hold (name, value, is_valid))."""
    return [name for name, _value, is_valid in checks if not is_valid]


def evaluate_monitors(metrics: Mapping[str, object]) -> dict[str, dict[str, object]]:
    """Return each monitor's exact trip condition; absent or malformed required data is unknown."""
    selection_delta = metrics.get("selection_delta_points")
    probe_delta = metrics.get("probe_delta_points")
    overfit_known = _measured_number(selection_delta) and _measured_number(probe_delta)
    overfit_tripped = bool(selection_delta > 0 and probe_delta <= OVERFIT_PROBE_DROP_POINTS) if overfit_known else None

    fallback_rate = metrics.get("fallback_rate")
    clamp_count = metrics.get("clamp_count")
    mode_only_rows = metrics.get("mode_only_correct_rows")
    reward_known = (
        _measured_number(fallback_rate) and _measured_count(clamp_count) and _measured_count(mode_only_rows)
    )
    reward_tripped = (
        bool(fallback_rate > FALLBACK_RATE_LIMIT or clamp_count > 0 or mode_only_rows > 0) if reward_known else None
    )

    drift_values = metrics.get("drift_losses")
    drift_known = isinstance(drift_values, Mapping) and all(
        _measured_number(drift_values.get(name)) for name in NO_REGRESSION_LIMITS
    )
    drift_tripped = (
        any(drift_values[name] > limit for name, limit in NO_REGRESSION_LIMITS.items()) if drift_known else None
    )

    consecutive_unaccepted = metrics.get("consecutive_unaccepted_runs")
    stagnation_known = _measured_count(consecutive_unaccepted)
    stagnation_tripped = (consecutive_unaccepted >= STAGNATION_RUN_LIMIT) if stagnation_known else None

    def _result(
        tripped: bool | None,
        *,
        baseline: str,
        threshold: object,
        window: str,
        evidence: Mapping[str, object],
        missing_inputs: list[str],
    ) -> dict[str, object]:
        return {
            "tripped": tripped,
            "baseline": baseline,
            "threshold": threshold,
            "window": window,
            "evidence": dict(evidence),
            "missing_inputs": missing_inputs,
        }

    return {
        "overfit": _result(
            overfit_tripped,
            baseline="selection and probe score deltas of this experiment against its pre-run scores",
            threshold={"selection_delta_points_above": 0, "probe_delta_points_at_or_below": OVERFIT_PROBE_DROP_POINTS},
            window="single experiment comparison of selection and probe deltas",
            evidence={"selection_delta_points": selection_delta, "probe_delta_points": probe_delta},
            missing_inputs=_unknown_inputs([
                ("selection_delta_points", selection_delta, _measured_number(selection_delta)),
                ("probe_delta_points", probe_delta, _measured_number(probe_delta)),
            ]),
        ),
        "reward_hacking": _result(
            reward_tripped,
            baseline="zero fallbacks, zero clamps, zero rows correct in only one decode mode",
            threshold={"fallback_rate_above": FALLBACK_RATE_LIMIT, "clamp_count_above": 0, "mode_only_rows_above": 0},
            window="single evaluation run",
            evidence={
                "fallback_rate": fallback_rate,
                "clamp_count": clamp_count,
                "mode_only_correct_rows": mode_only_rows,
            },
            missing_inputs=_unknown_inputs([
                ("fallback_rate", fallback_rate, _measured_number(fallback_rate)),
                ("clamp_count", clamp_count, _measured_count(clamp_count)),
                ("mode_only_correct_rows", mode_only_rows, _measured_count(mode_only_rows)),
            ]),
        ),
        "drift": _result(
            drift_tripped,
            baseline="pre-declared no-regression losses",
            threshold=dict(NO_REGRESSION_LIMITS),
            window="single evaluation on the 45-token and story sets",
            evidence=dict(drift_values) if isinstance(drift_values, Mapping) else {},
            missing_inputs=[] if drift_known else ["drift_losses (loss_45tok, loss_story)"],
        ),
        "stagnation": _result(
            stagnation_tripped,
            baseline="at least one accepted experiment per run",
            threshold={"consecutive_unaccepted_runs_at_least": STAGNATION_RUN_LIMIT},
            window=f"{STAGNATION_RUN_LIMIT} consecutive experiment runs with no accepted result",
            evidence={"consecutive_unaccepted_runs": consecutive_unaccepted},
            missing_inputs=[] if stagnation_known else ["consecutive_unaccepted_runs"],
        ),
    }
