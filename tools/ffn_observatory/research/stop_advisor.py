"""F86 round stop advisor: advice only, never a stop [host].

Input: the accepted dream-round records from round_ledger.read_dream_rounds. Rejected rounds are ignored.

Noise rule. The caller declares it (NoiseRule). A failure bucket gained in a round when its row count falls by at
least minimum_rows_drop_per_bucket (the drop is before minus after). A round has a bucket gain when at least one of
its declared failure buckets gained. largest_bucket_drop_rows is the largest such drop, or None when the round
declares no failure buckets (unknown, not zero).

Flags:
  - a round with no bucket gain under the noise rule is flagged, with its round id and its largest measured drop;
  - reaching MAXIMUM_ACCEPTED_ROUNDS accepted rounds is flagged (the round cap of the E042 protocol).
advice is "stop_recommended" when any flag is raised, otherwise "continue". The advisor returns a value and writes
nothing; advisory_only is always True.

decide_next_round is the only place advice meets a hard stop. A HardStop declared by the run owner (for example an
exhausted session budget) always wins: the decision is "stop" whatever the advice says. Advice never clears a hard stop.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

MAXIMUM_ACCEPTED_ROUNDS = 3
ADVICE_CONTINUE = "continue"
ADVICE_STOP_RECOMMENDED = "stop_recommended"
DECISION_CONTINUE = "continue"
DECISION_STOP = "stop"


@dataclass(frozen=True)
class NoiseRule:
    minimum_rows_drop_per_bucket: int

    def __post_init__(self) -> None:
        if (
            not isinstance(self.minimum_rows_drop_per_bucket, int)
            or isinstance(self.minimum_rows_drop_per_bucket, bool)
            or self.minimum_rows_drop_per_bucket < 1
        ):
            raise ValueError(
                f"minimum_rows_drop_per_bucket must be a positive integer, got {self.minimum_rows_drop_per_bucket!r}"
            )


@dataclass(frozen=True)
class RoundFlag:
    round_id: str
    round_index: int
    gained_buckets: tuple[str, ...]
    has_bucket_gain: bool
    largest_bucket_drop_rows: int | None = None


@dataclass(frozen=True)
class StopAdvice:
    advice: str
    reasons: tuple[str, ...]
    round_flags: tuple[RoundFlag, ...]
    accepted_round_count: int
    advisory_only: bool
    attempted_round_count: int = 0
    rejected_round_count: int = 0


@dataclass(frozen=True)
class HardStop:
    """A stop the run owner has already decided on, such as an exhausted budget. Advice cannot override it."""

    reason: str

    def __post_init__(self) -> None:
        if not isinstance(self.reason, str) or not self.reason.strip():
            raise ValueError("hard stop reason must be non-empty text")


@dataclass(frozen=True)
class RoundDecision:
    decision: str
    reasons: tuple[str, ...]
    advice_overridden_by_hard_stop: bool


def _bucket_drops_of_round(round_record: dict) -> dict[str, int]:
    round_id = round_record.get("round_id", "<no round id>")
    before = round_record.get("bucket_counts_before", {})
    after = round_record.get("bucket_counts_after", {})
    drops: dict[str, int] = {}
    for bucket in round_record.get("failure_buckets", []):
        if bucket not in before or bucket not in after:
            raise ValueError(f"round {round_id!r} is missing bucket {bucket!r} in its before or after counts")
        drops[bucket] = before[bucket] - after[bucket]
    return drops


def _rows(count: int) -> str:
    return f"{count} row" if count == 1 else f"{count} rows"


def advise_on_dream_rounds(rounds: Sequence[dict], noise_rule: NoiseRule) -> StopAdvice:
    if not isinstance(noise_rule, NoiseRule):
        raise TypeError("noise_rule must be a NoiseRule with a declared minimum_rows_drop_per_bucket")
    accepted_rounds = [round_record for round_record in rounds if round_record.get("status") == "accepted"]
    rejected_round_count = len(rounds) - len(accepted_rounds)

    round_flags: list[RoundFlag] = []
    reasons: list[str] = []
    for round_index, round_record in enumerate(accepted_rounds, start=1):
        round_id = round_record["round_id"]
        drops = _bucket_drops_of_round(round_record)
        gained = tuple(sorted(bucket for bucket, drop in drops.items() if drop >= noise_rule.minimum_rows_drop_per_bucket))
        has_gain = len(gained) > 0
        largest_drop = max(drops.values()) if drops else None
        round_flags.append(
            RoundFlag(
                round_id=round_id,
                round_index=round_index,
                gained_buckets=gained,
                has_bucket_gain=has_gain,
                largest_bucket_drop_rows=largest_drop,
            )
        )
        if not has_gain:
            measured = (
                "no failure buckets declared"
                if largest_drop is None
                else f"largest failure-bucket drop was {_rows(largest_drop)}"
            )
            reasons.append(
                f"round {round_id} has no bucket gain under the noise rule: {measured} "
                f"(minimum drop {noise_rule.minimum_rows_drop_per_bucket} rows per failure bucket)"
            )

    if len(accepted_rounds) >= MAXIMUM_ACCEPTED_ROUNDS:
        reasons.append(f"{len(accepted_rounds)} accepted rounds reached the cap of {MAXIMUM_ACCEPTED_ROUNDS} rounds")

    return StopAdvice(
        advice=ADVICE_STOP_RECOMMENDED if reasons else ADVICE_CONTINUE,
        reasons=tuple(reasons),
        round_flags=tuple(round_flags),
        accepted_round_count=len(accepted_rounds),
        advisory_only=True,
        attempted_round_count=len(rounds),
        rejected_round_count=rejected_round_count,
    )


def decide_next_round(advice: StopAdvice, hard_stop: HardStop | None) -> RoundDecision:
    """Combine advice with the run owner's hard stop. A hard stop is final; advice only applies when none is set."""
    if not isinstance(advice, StopAdvice):
        raise TypeError("advice must come from advise_on_dream_rounds")
    if hard_stop is not None:
        if not isinstance(hard_stop, HardStop):
            raise TypeError("hard_stop must be a HardStop or None")
        return RoundDecision(
            decision=DECISION_STOP,
            reasons=(f"hard stop: {hard_stop.reason}",) + advice.reasons,
            advice_overridden_by_hard_stop=advice.advice == ADVICE_CONTINUE,
        )
    if advice.advice == ADVICE_STOP_RECOMMENDED:
        return RoundDecision(decision=DECISION_STOP, reasons=advice.reasons, advice_overridden_by_hard_stop=False)
    return RoundDecision(decision=DECISION_CONTINUE, reasons=(), advice_overridden_by_hard_stop=False)
