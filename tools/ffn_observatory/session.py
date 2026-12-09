"""Observation session: batch lifecycle and complete-batch validation (contract F02, state register section 18).

Lifecycle of one batch: idle -> collecting (begin_batch) -> routing and bank emissions -> validated (end_batch)
-> committed through the sink. Any failure before the sink call discards the whole batch (abort_batch).

Eligibility for a routed bank is ``observation & (routed_expert == expert)``. For anchor and dense banks it is
``observation``. Routed experts that the model did not compute are allowed only when no observation row was
routed to them, which is checked here.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field

import numpy as np

from tools.ffn_observatory.aggregate import (
    STAGE_VALUE_NAMES,
    BankAccumulator,
    QuantizationSpec,
    reduce_bank_observation,
    reduce_router_diagnostics,
)
from tools.ffn_observatory.context import BatchContext
from tools.ffn_observatory.identity import (
    BANK_KIND_ANCHOR,
    BANK_KIND_DENSE,
    BANK_KIND_ROUTED,
    ModelTopology,
    serialize_bank_identifier,
)

NONFINITE_POLICY_FAIL = "fail"
NONFINITE_POLICY_DIAGNOSTIC = "diagnostic"


class IllegalTransitionError(RuntimeError):
    """A command was issued in a session state that does not allow it."""


class DuplicateObservationError(ValueError):
    """The same bank or layer emitted twice in one batch."""


class MissingObservationError(ValueError):
    """A required bank or layer was not emitted, and it was not provably unrouted."""


class NonfiniteValueError(ValueError):
    """An eligible observation produced NaN or infinity under the fail policy."""


def _to_numpy(value: object) -> np.ndarray:
    """Convert a NumPy array, or a torch-like tensor exposing detach/cpu/numpy, into a NumPy array."""
    if isinstance(value, np.ndarray):
        return value
    if hasattr(value, "detach"):
        return value.detach().cpu().numpy()
    return np.asarray(value)


@dataclass(frozen=True)
class BatchRecord:
    """A complete, validated batch ready for one atomic commit."""

    batch_ordinal: int
    sample_ids: tuple[str, ...]
    phase: str
    layer_opportunities: dict[int, int]
    bank_accumulators: dict[str, BankAccumulator]
    skipped_bank_identifiers: tuple[str, ...]
    observation_row_count: int
    epsilon: float
    banks_quantization: dict[str, QuantizationSpec | None] = field(default_factory=dict)
    scope: str = "teacher_forced"
    runtime_origin_count: int = 0
    router_diagnostics: dict[int, object] = field(default_factory=dict)


class ObservationSession:
    """Collects one batch at a time from model observer callbacks.

    The model calls ``record_routing`` once per layer and ``record_routed_bank`` / ``record_anchor_bank`` once per
    computed bank. The runner calls ``begin_batch`` before the forward and ``end_batch`` after it.
    """

    def __init__(
        self,
        topology: ModelTopology,
        *,
        epsilon: float = 0.0,
        nonfinite_policy: str = NONFINITE_POLICY_FAIL,
        histogram_bin_edges: tuple[float, ...] | None = None,
        commit_sink: Callable[[BatchRecord], object] | None = None,
    ) -> None:
        if nonfinite_policy not in (NONFINITE_POLICY_FAIL, NONFINITE_POLICY_DIAGNOSTIC):
            raise ValueError(f"unknown nonfinite policy {nonfinite_policy!r}")
        if not np.isfinite(epsilon) or epsilon < 0:
            raise ValueError(f"epsilon must be a finite nonnegative number, got {epsilon!r}")
        self.topology = topology
        self.epsilon = float(epsilon)
        self.nonfinite_policy = nonfinite_policy
        self.histogram_bin_edges = histogram_bin_edges
        self._commit_sink = commit_sink
        self._state = "idle"
        self._context: BatchContext | None = None
        self._routing: dict[int, np.ndarray] = {}
        self._router_diagnostics = {}
        self._deltas: dict[str, BankAccumulator] = {}
        self._quantization: dict[str, QuantizationSpec | None] = {}
        self._owned_positions: set[tuple[str, int]] = set()
        self._pending_positions: set[tuple[str, int]] = set()
        self._observation_mask: np.ndarray | None = None

    @property
    def state(self) -> str:
        return self._state

    def begin_batch(self, context: BatchContext) -> None:
        if self._state != "idle":
            raise IllegalTransitionError("begin_batch called while another batch is open")
        if not isinstance(context, BatchContext):
            raise TypeError("begin_batch requires a BatchContext")
        self._context = context
        self._observation_mask = context.observation_mask().copy()
        if context.scope == "new_positions":
            if context.original_positions is None:
                self._context = None
                self._observation_mask = None
                raise ValueError("new_positions scope requires original_positions for every token row")
            positions = np.asarray(context.original_positions)
            eligible = self._observation_mask
            if np.any(eligible & (positions < 0)):
                self._context = None
                self._observation_mask = None
                raise ValueError("new_positions scope requires nonnegative original_positions on eligible rows")
            for row, sample_id in enumerate(context.sample_ids):
                for column in range(context.sequence_length):
                    position = int(positions[row, column])
                    if not eligible[row, column] or position < 0:
                        continue
                    key = (sample_id, position)
                    if key in self._owned_positions or key in self._pending_positions:
                        eligible[row, column] = False
                    else:
                        self._pending_positions.add(key)
            self._observation_mask = eligible
        elif context.token_origins is not None:
            # Teacher-forced corpus rows are observations regardless of their source. Runtime tokens are retained
            # as provenance and are not silently dropped from this declared corpus scope.
            pass
        self._routing = {}
        self._router_diagnostics = {}
        self._deltas = {}
        self._quantization = {}
        self._state = "collecting"

    def abort_batch(self) -> None:
        """Discard the open batch. Safe to call in any state; nothing reaches durable storage."""
        self._context = None
        self._observation_mask = None
        self._pending_positions = set()
        self._routing = {}
        self._router_diagnostics = {}
        self._deltas = {}
        self._quantization = {}
        self._state = "idle"

    def record_routing(self, layer_index: int, expert_indices: object, router_logits: object | None = None) -> None:
        self._require_collecting()
        if layer_index not in self.topology.layer_indices():
            raise ValueError(f"layer {layer_index} is not in the topology")
        if layer_index in self._routing:
            raise DuplicateObservationError(f"routing for layer {layer_index} recorded twice in one batch")
        routed = self.topology.routed_banks_for_layer(layer_index)
        if not routed:
            raise ValueError(f"layer {layer_index} has no routed banks to route to")
        indices = _to_numpy(expert_indices)
        expected_shape = self._context.valid_mask.shape
        if indices.shape != expected_shape:
            raise ValueError(f"expert indices shape {indices.shape} does not match batch shape {expected_shape}")
        if not np.issubdtype(indices.dtype, np.integer):
            raise ValueError("expert indices must be integers")
        if indices.size and (indices.min() < 0 or indices.max() >= len(routed)):
            raise ValueError(f"expert index outside [0, {len(routed)}) for layer {layer_index}")
        self._routing[layer_index] = indices.astype(np.int64)
        self._router_diagnostics[layer_index] = reduce_router_diagnostics(
            indices,
            len(routed),
            eligible_mask=self._observation_mask,
            router_logits=None if router_logits is None else _to_numpy(router_logits),
        )

    def record_routed_bank(
        self,
        layer_index: int,
        expert_index: int,
        final_values: object,
        *,
        stage_values: Mapping[str, object] | None = None,
        selection_mask: object | None = None,
        quantization: Mapping[str, object] | None = None,
    ) -> None:
        if layer_index not in self._routing:
            raise IllegalTransitionError(f"routing for layer {layer_index} must be recorded before its routed banks")
        bank_identifier = serialize_bank_identifier(layer_index, BANK_KIND_ROUTED, expert_index)
        eligible = self._observation_mask & (self._routing[layer_index] == expert_index)
        self._record_bank(bank_identifier, eligible, final_values, stage_values, selection_mask, quantization)

    def record_anchor_bank(
        self,
        layer_index: int,
        final_values: object,
        *,
        stage_values: Mapping[str, object] | None = None,
        selection_mask: object | None = None,
        quantization: Mapping[str, object] | None = None,
    ) -> None:
        bank_identifier = serialize_bank_identifier(layer_index, BANK_KIND_ANCHOR, None)
        self._record_bank(
            bank_identifier,
            self._observation_mask,
            final_values,
            stage_values,
            selection_mask,
            quantization,
        )

    def record_dense_bank(
        self,
        layer_index: int,
        final_values: object,
        *,
        stage_values: Mapping[str, object] | None = None,
        selection_mask: object | None = None,
        quantization: Mapping[str, object] | None = None,
    ) -> None:
        bank_identifier = serialize_bank_identifier(layer_index, BANK_KIND_DENSE, None)
        self._record_bank(
            bank_identifier,
            self._observation_mask,
            final_values,
            stage_values,
            selection_mask,
            quantization,
        )

    def end_batch(self) -> BatchRecord:
        """Validate that every expected emission is present, then commit the batch atomically through the sink."""
        self._require_collecting()
        try:
            record = self._build_record()
            if self._commit_sink is not None:
                self._commit_sink(record)
            self._owned_positions.update(self._pending_positions)
        finally:
            self.abort_batch()
        return record

    # internal helpers

    def _require_collecting(self) -> None:
        if self._state != "collecting":
            raise IllegalTransitionError(f"command issued in state {self._state!r}; expected 'collecting'")

    def _record_bank(
        self,
        bank_identifier: str,
        eligible: np.ndarray,
        final_values: object,
        stage_values: Mapping[str, object] | None,
        selection_mask: object | None,
        quantization_spec: Mapping[str, object] | None,
    ) -> None:
        bank = self.topology.bank(bank_identifier)
        if bank_identifier in self._deltas:
            raise DuplicateObservationError(f"bank {bank_identifier} emitted twice in one batch")
        values = _to_numpy(final_values)
        expected_shape = (*self._context.valid_mask.shape, bank.neuron_count)
        if values.shape != expected_shape:
            raise ValueError(f"bank {bank_identifier} values have shape {values.shape}, expected {expected_shape}")
        if self.nonfinite_policy == NONFINITE_POLICY_FAIL:
            nonfinite_rows = (~np.isfinite(values[eligible])).sum()
            if nonfinite_rows:
                raise NonfiniteValueError(
                    f"bank {bank_identifier} produced {int(nonfinite_rows)} nonfinite values on eligible rows"
                )
        quantization = QuantizationSpec(**dict(quantization_spec)) if quantization_spec is not None else None
        stages = {}
        for name, array in dict(stage_values or {}).items():
            if name not in STAGE_VALUE_NAMES:
                raise ValueError(f"unknown stage value {name!r}")
            stages[name] = _to_numpy(array)
        selection = None if selection_mask is None else _to_numpy(selection_mask)
        self._deltas[bank_identifier] = reduce_bank_observation(
            values,
            eligible,
            bank_identifier=bank_identifier,
            epsilon=self.epsilon,
            quantization=quantization,
            selection_mask=selection,
            stage_values=stages,
            observation_ordinals=(
                self._context.original_positions
                if self._context.original_positions is not None
                else np.broadcast_to(
                    np.arange(self._context.sequence_length, dtype=np.int64), self._context.valid_mask.shape
                )
            ),
            histogram_bin_edges=self.histogram_bin_edges,
            allow_nonfinite=self.nonfinite_policy == NONFINITE_POLICY_DIAGNOSTIC,
            ordinal_offset=self._context.batch_ordinal * int(np.prod(self._context.valid_mask.shape)),
        )
        self._quantization[bank_identifier] = quantization

    def _build_record(self) -> BatchRecord:
        context = self._context
        observation = self._observation_mask
        layer_opportunities: dict[int, int] = {}
        skipped: list[str] = []
        for layer_index in self.topology.layer_indices():
            if layer_index not in self._routing:
                raise MissingObservationError(f"layer {layer_index} has no routing record in this batch")
            layer_opportunities[layer_index] = int(observation.sum())
            routing = self._routing.get(layer_index)
            for bank in self.topology.routed_banks_for_layer(layer_index):
                if bank.bank_identifier in self._deltas:
                    continue
                if routing is None:
                    raise MissingObservationError(f"routed bank {bank.bank_identifier} missing")
                if np.any(observation & (routing == bank.expert_index)):
                    raise MissingObservationError(
                        f"routed bank {bank.bank_identifier} has eligible rows but was not emitted"
                    )
                skipped.append(bank.bank_identifier)
            for bank in self.topology.non_routed_banks_for_layer(layer_index):
                if bank.bank_identifier not in self._deltas:
                    raise MissingObservationError(f"bank {bank.bank_identifier} missing from batch")
        for bank_identifier in self._deltas:
            self.topology.bank(bank_identifier)
        return BatchRecord(
            batch_ordinal=context.batch_ordinal,
            sample_ids=context.sample_ids,
            phase=context.phase,
            # Keep raw scope and origin provenance alongside the common aggregate payload.
            layer_opportunities=layer_opportunities,
            bank_accumulators=dict(self._deltas),
            skipped_bank_identifiers=tuple(skipped),
            observation_row_count=int(observation.sum()),
            epsilon=self.epsilon,
            banks_quantization=dict(self._quantization),
            scope=context.scope,
            runtime_origin_count=int(context.runtime_origin_mask().sum()),
            router_diagnostics=dict(self._router_diagnostics),
        )
