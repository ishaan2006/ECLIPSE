"""Paired gate calculator (R46) and final no-regression checks.

For two candidates scored on identical row IDs:
    b = wrong -> right (candidate gains), c = right -> wrong (candidate losses).
The one-sided exact sign test is P[Binomial(b + c, 0.5) >= b], with p = 1 when b + c = 0.
Protocol thresholds are configuration, versioned with the protocol. A missing outcome or metric is "pending",
never a pass. Results are protocol gate outcomes, not multiple-comparison corrected evidence.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from fractions import Fraction
from math import comb, isnan

GATE_PASS = "pass"
GATE_FAIL = "fail"
GATE_PENDING = "pending"


@dataclass(frozen=True)
class SelectionGateProtocol:
    """Selection gate thresholds. The defaults are the thresholds recorded in the current research plan."""

    protocol_version: str = "selection-paired-gate-v1"
    minimum_net_gain_rows: int = 5
    maximum_one_sided_p_value: float = 0.1

    def __post_init__(self) -> None:
        if self.minimum_net_gain_rows < 0:
            raise ValueError("minimum_net_gain_rows cannot be negative")
        if not 0 < self.maximum_one_sided_p_value <= 1:
            raise ValueError("maximum_one_sided_p_value must be in (0, 1]")


@dataclass(frozen=True)
class PairedSelectionResult:
    status: str
    wins_b: int
    losses_c: int
    row_count: int
    unscored_row_ids: tuple[str, ...]
    one_sided_p_value: float | None
    net_gain_rows: int | None
    protocol_version: str
    reason: str


def one_sided_exact_sign_test_p_value(wins: int, losses: int) -> float:
    """P[Binomial(wins + losses, 1/2) >= wins]. Exact rational arithmetic, converted to float at the end."""
    if wins < 0 or losses < 0:
        raise ValueError("discordant counts cannot be negative")
    trials = wins + losses
    if trials == 0:
        return 1.0
    tail = sum(comb(trials, index) for index in range(wins, trials + 1))
    return float(Fraction(tail, 2**trials))


def evaluate_paired_selection_gate(
    incumbent_outcomes: Mapping[str, bool | None],
    candidate_outcomes: Mapping[str, bool | None],
    *,
    incumbent_mode: str,
    candidate_mode: str,
    protocol: SelectionGateProtocol | None = None,
) -> PairedSelectionResult:
    """Join by exact row ID and apply the selection gate.

    Outcomes are True (correct), False (wrong), or None (unscored). Mismatched row sets or modes are errors.
    Any unscored row makes the gate pending; it never counts as a win, a loss, or a pass.
    """
    protocol = protocol or SelectionGateProtocol()
    if incumbent_mode != candidate_mode:
        raise ValueError(f"decode modes differ: incumbent {incumbent_mode!r} vs candidate {candidate_mode!r}")
    if set(incumbent_outcomes) != set(candidate_outcomes):
        only_incumbent = sorted(set(incumbent_outcomes) - set(candidate_outcomes))
        only_candidate = sorted(set(candidate_outcomes) - set(incumbent_outcomes))
        raise ValueError(
            f"row sets differ: only incumbent {only_incumbent[:5]}, only candidate {only_candidate[:5]}"
        )
    row_ids = sorted(incumbent_outcomes)
    unscored = tuple(
        row_id for row_id in row_ids if incumbent_outcomes[row_id] is None or candidate_outcomes[row_id] is None
    )
    if unscored:
        return PairedSelectionResult(
            status=GATE_PENDING,
            wins_b=0,
            losses_c=0,
            row_count=len(row_ids),
            unscored_row_ids=unscored,
            one_sided_p_value=None,
            net_gain_rows=None,
            protocol_version=protocol.protocol_version,
            reason=f"{len(unscored)} rows are unscored on one side",
        )
    wins = sum(1 for row_id in row_ids if candidate_outcomes[row_id] and not incumbent_outcomes[row_id])
    losses = sum(1 for row_id in row_ids if incumbent_outcomes[row_id] and not candidate_outcomes[row_id])
    p_value = one_sided_exact_sign_test_p_value(wins, losses)
    net_gain = wins - losses
    passes = net_gain >= protocol.minimum_net_gain_rows and p_value < protocol.maximum_one_sided_p_value
    return PairedSelectionResult(
        status=GATE_PASS if passes else GATE_FAIL,
        wins_b=wins,
        losses_c=losses,
        row_count=len(row_ids),
        unscored_row_ids=(),
        one_sided_p_value=p_value,
        net_gain_rows=net_gain,
        protocol_version=protocol.protocol_version,
        reason=(
            f"net gain {net_gain} (threshold {protocol.minimum_net_gain_rows}); "
            f"one-sided p {p_value:.6g} (threshold < {protocol.maximum_one_sided_p_value})"
        ),
    )


@dataclass(frozen=True)
class NoRegressionCheck:
    name: str
    metric_value: float | None
    comparison: str
    threshold: float


FINAL_NO_REGRESSION_CHECKS = (
    NoRegressionCheck(name="45_token_loss", metric_value=None, comparison="<=", threshold=3.858),
    NoRegressionCheck(name="story_loss", metric_value=None, comparison="<=", threshold=4.239),
    NoRegressionCheck(name="syntax_rate", metric_value=None, comparison=">=", threshold=0.98),
)


def evaluate_final_no_regression(metrics: Mapping[str, float | None]) -> dict[str, str]:
    """Return pass/fail/pending for each final check. A missing metric is pending, never a pass."""
    outcomes: dict[str, str] = {}
    for check in FINAL_NO_REGRESSION_CHECKS:
        value = metrics.get(check.name)
        if value is None:
            outcomes[check.name] = GATE_PENDING
            continue
        if isnan(value) or value in (float("inf"), float("-inf")):
            outcomes[check.name] = GATE_FAIL
            continue
        if check.comparison == "<=":
            outcomes[check.name] = GATE_PASS if value <= check.threshold else GATE_FAIL
        else:
            outcomes[check.name] = GATE_PASS if value >= check.threshold else GATE_FAIL
    return outcomes
