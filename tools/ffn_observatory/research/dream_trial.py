"""Dream trial runner (F87 / R87) [host].

Each candidate batch gets one 50-iteration trial, started from a fresh deep copy of the same incumbent. The
selection-loss improvement is (incumbent loss - trained loss). The top 30% (ceil, at least one when any trial
succeeded) are kept. Ties break on batch_id, so ranking is reproducible. Failed trials are recorded and never
selected. The training call is injected, so this module never loads a model.
"""

from __future__ import annotations

import copy
import hashlib
import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field

from tools.ffn_observatory.research.dream_generator import check_replay_quota

TRIAL_ITERATIONS = 50
KEEP_FRACTION_NUMERATOR = 3
KEEP_FRACTION_DENOMINATOR = 10


class IncumbentChangedError(RuntimeError):
    """A trial changed the incumbent's weights. The runner refuses to continue."""


@dataclass(frozen=True)
class CandidateBatch:
    batch_id: str
    row_ids: tuple
    row_sources: tuple[str, ...] = ()


@dataclass(frozen=True)
class TrialRecord:
    batch_id: str
    status: str  # "ok" or "failed"
    improvement: float | None
    error: str | None


@dataclass(frozen=True)
class TrialReport:
    records: list[TrialRecord]
    ranking: list[str]
    selected_batch_ids: list[str]
    keep_count: int
    trial_iterations: int = TRIAL_ITERATIONS
    incumbent_fingerprint: str = ""
    extra: dict = field(default_factory=dict)


def keep_count(number_of_candidate_batches: int) -> int:
    """ceil(30% of the candidates), at least one when there is any candidate, zero for none."""
    if number_of_candidate_batches < 0:
        raise ValueError(f"candidate count must be non-negative, got {number_of_candidate_batches}")
    if number_of_candidate_batches == 0:
        return 0
    return max(1, -(-KEEP_FRACTION_NUMERATOR * number_of_candidate_batches // KEEP_FRACTION_DENOMINATOR))


def _as_plain_list(value) -> list:
    if hasattr(value, "detach"):
        return value.detach().cpu().tolist()
    return value


def state_fingerprint(state: Mapping) -> str:
    """SHA-256 over every entry's name and values, in sorted key order. Changes if any value changes."""
    payload = {name: _as_plain_list(state[name]) for name in sorted(state)}
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()


def run_dream_trials(
    incumbent_state: Mapping,
    candidate_batches: Sequence[CandidateBatch],
    *,
    train_function: Callable[..., Mapping],
    selection_loss_function: Callable[[Mapping], float],
) -> TrialReport:
    """Plan and run one trial per candidate batch; return the ranking and the selected batch ids.

    train_function(state_copy, batch, iterations=TRIAL_ITERATIONS) returns the trained state.
    selection_loss_function(state) returns a loss where lower is better.
    """
    batch_ids = [batch.batch_id for batch in candidate_batches]
    if any(not batch_id for batch_id in batch_ids) or len(set(batch_ids)) != len(batch_ids):
        raise ValueError("candidate batch IDs must be non-empty and unique")
    for batch in candidate_batches:
        if len(batch.row_ids) != len(batch.row_sources):
            raise ValueError(f"candidate batch {batch.batch_id!r} must label every row occurrence with a source")
        check_replay_quota(batch.row_sources)

    incumbent_before = state_fingerprint(incumbent_state)
    baseline_loss = selection_loss_function(copy.deepcopy(dict(incumbent_state)))

    records: list[TrialRecord] = []
    for batch in sorted(candidate_batches, key=lambda candidate: candidate.batch_id):
        try:
            trained_state = train_function(copy.deepcopy(dict(incumbent_state)), batch,
                                           iterations=TRIAL_ITERATIONS)
            trained_loss = selection_loss_function(trained_state)
            improvement = baseline_loss - trained_loss
            record = TrialRecord(batch.batch_id, "ok", float(improvement), None)
        except Exception as error:  # noqa: BLE001 - any trainer failure is recorded as a failed trial, never dropped
            record = TrialRecord(batch.batch_id, "failed", None, f"{type(error).__name__}: {error}")
        if state_fingerprint(incumbent_state) != incumbent_before:
            raise IncumbentChangedError(f"trial {batch.batch_id} changed the incumbent weights")
        records.append(record)

    successful = [record for record in records if record.status == "ok"]
    ranked = sorted(successful, key=lambda record: (-record.improvement, record.batch_id))
    ranking = [record.batch_id for record in ranked] + [
        record.batch_id for record in records if record.status != "ok"]
    count = keep_count(len(candidate_batches))
    selected = [record.batch_id for record in ranked[:count]]
    return TrialReport(records=records, ranking=ranking, selected_batch_ids=selected, keep_count=count,
                       incumbent_fingerprint=incumbent_before)
