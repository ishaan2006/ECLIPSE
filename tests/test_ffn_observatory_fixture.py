"""Hand-computed FFN Observatory fixture (F01-F03, section 5 of the implementation prompt).

Layout, one layer, B=2 sequences, T=3 positions:
  sample s0: valid rows p0, p1, p2     routing: experts [0, 1, 0]
  sample s1: valid rows p0, p1; p2 is padding but still routed to expert 1 by the model's argmax.
Expert 0 is computed (it is routed somewhere). Its unrouted rows hold sentinel 9.0 so that counting them
would change the result. Expert 1 is computed on rows it does not own (sentinel 7.0). Expert 2 is never routed
and is therefore skipped. The anchor bank (2 neurons) is eligible on every valid row, including rows routed to
other experts, and excludes padding (sentinel 5.0 on the padding row).

Every expected number below was written by hand from the fixture values, not derived from code.
"""

from __future__ import annotations

import numpy as np
import pytest

from tools.ffn_observatory.context import BatchContext, mark_runtime_insertions
from tools.ffn_observatory.identity import (
    BANK_KIND_ANCHOR,
    BANK_KIND_ROUTED,
    BankTopology,
    ModelTopology,
    serialize_bank_identifier,
)
from tools.ffn_observatory.session import (
    DuplicateObservationError,
    IllegalTransitionError,
    MissingObservationError,
    NonfiniteValueError,
    ObservationSession,
)

E0 = "layer:0/routed:0"
E1 = "layer:0/routed:1"
E2 = "layer:0/routed:2"
ANCHOR = "layer:0/anchor"


def fixture_topology() -> ModelTopology:
    banks = (
        BankTopology(E0, 0, BANK_KIND_ROUTED, 0, 4),
        BankTopology(E1, 0, BANK_KIND_ROUTED, 1, 4),
        BankTopology(E2, 0, BANK_KIND_ROUTED, 2, 4),
        BankTopology(ANCHOR, 0, BANK_KIND_ANCHOR, None, 2),
    )
    return ModelTopology(model_fingerprint="fixture-fp", banks=banks)


def fixture_context(batch_ordinal: int = 0) -> BatchContext:
    valid = np.array([[True, True, True], [True, True, False]])
    return BatchContext(
        batch_ordinal=batch_ordinal,
        sample_ids=("s0", "s1"),
        valid_mask=valid,
        observe_mask=np.ones_like(valid),
    )


def fixture_routing() -> np.ndarray:
    return np.array([[0, 1, 0], [1, 0, 1]], dtype=np.int64)


def expert_zero_values() -> np.ndarray:
    values = np.full((2, 3, 4), 9.0)  # sentinel on unrouted computed rows
    values[0, 0] = [0.5, 0.0, -1.5, 0.0]
    values[0, 2] = [0.0, 0.0, 2.0, 0.75]
    values[1, 1] = [0.25, 0.0, -0.5, 0.0]
    return values


def expert_zero_selection() -> np.ndarray:
    selection = np.zeros((2, 3, 4), dtype=bool)
    selection[0, 0] = [True, True, True, False]
    selection[0, 2] = [False, True, True, True]
    selection[1, 1] = [True, True, True, False]
    return selection


def expert_one_values() -> np.ndarray:
    values = np.full((2, 3, 4), 7.0)  # sentinel on rows routed elsewhere or padded
    values[0, 1] = [0.0, 3.0, 0.0, 0.0]
    values[1, 0] = [0.0, -0.25, 0.0, 0.0]
    return values


def anchor_values() -> np.ndarray:
    values = np.zeros((2, 3, 2))
    values[0, 0] = [1.0, 0.0]
    values[0, 2] = [0.0, -2.0]
    values[1, 1] = [0.5, 0.0]
    values[1, 2] = [5.0, 5.0]  # padding sentinel: must never be counted
    return values


def run_fixture_batch(session: ObservationSession) -> None:
    session.begin_batch(fixture_context())
    session.record_routing(0, fixture_routing())
    session.record_routed_bank(
        0,
        0,
        expert_zero_values(),
        stage_values=None,
        selection_mask=expert_zero_selection(),
    )
    session.record_routed_bank(0, 1, expert_one_values())
    session.record_anchor_bank(0, anchor_values())


def test_routed_counts_match_hand_computed_values() -> None:
    records = []
    session = ObservationSession(fixture_topology(), epsilon=0.0, commit_sink=records.append)
    run_fixture_batch(session)
    session.end_batch()
    record = records[0]

    assert record.layer_opportunities == {0: 5}
    assert record.skipped_bank_identifiers == (E2,)
    assert record.observation_row_count == 5

    expert0 = record.bank_accumulators[E0]
    assert expert0.bank_opportunities == 3  # s0p0, s0p2, s1p1; the sentinel rows are not counted
    assert expert0.activation_count.tolist() == [2, 0, 3, 1]
    assert expert0.finite_count.tolist() == [3, 3, 3, 3]
    assert expert0.zero_count.tolist() == [1, 3, 0, 2]
    assert expert0.positive_count.tolist() == [2, 0, 1, 1]
    assert expert0.negative_count.tolist() == [0, 0, 2, 0]
    assert expert0.optional_counts["selected_count"].tolist() == [2, 3, 3, 1]
    # Neuron 1 is selected three times with value zero: selected-zero slots, not activations.
    assert expert0.optional_counts["selected_count"][1] - expert0.activation_count[1] == 3
    assert expert0.mean[0] == pytest.approx(0.25)
    assert expert0.m2[0] == pytest.approx(0.125)
    assert expert0.mean[2] == pytest.approx(0.0)
    assert expert0.m2[2] == pytest.approx(6.5)
    assert expert0.sum_abs.tolist() == pytest.approx([0.75, 0.0, 4.0, 0.75])
    assert expert0.active_sum.tolist() == pytest.approx([0.75, 0.0, 0.0, 0.75])
    assert expert0.minimum[2] == pytest.approx(-1.5)
    assert expert0.maximum[2] == pytest.approx(2.0)

    expert1 = record.bank_accumulators[E1]
    assert expert1.bank_opportunities == 2  # s0p1 and s1p0; padding s1p2 is excluded though routed here
    assert expert1.activation_count.tolist() == [0, 2, 0, 0]
    assert expert1.positive_count.tolist() == [0, 1, 0, 0]
    assert expert1.negative_count.tolist() == [0, 1, 0, 0]
    assert expert1.mean[1] == pytest.approx(1.375)
    assert expert1.m2[1] == pytest.approx(5.28125)
    assert expert1.maximum[1] == pytest.approx(3.0)
    assert expert1.minimum[1] == pytest.approx(-0.25)

    anchor = record.bank_accumulators[ANCHOR]
    assert anchor.bank_opportunities == 5  # every valid row, including rows routed to other experts
    assert anchor.activation_count.tolist() == [2, 1]
    assert anchor.zero_count.tolist() == [3, 4]
    assert anchor.negative_count.tolist() == [0, 1]
    assert anchor.mean[0] == pytest.approx(0.3)


def test_session_captures_active_ordinals_histograms_and_router_diagnostics() -> None:
    records = []
    session = ObservationSession(
        fixture_topology(), histogram_bin_edges=(0.0, 0.5, 1.0, float("inf")), commit_sink=records.append
    )
    session.begin_batch(fixture_context())
    session.record_routing(0, fixture_routing(), router_logits=np.array([
        [[3.0, 1.0, 0.0], [0.0, 2.0, 1.0], [1.0, 0.0, 0.0]],
        [[0.0, 2.0, 1.0], [2.0, 1.0, 0.0], [0.0, 1.0, 2.0]],
    ]))
    session.record_routed_bank(0, 0, expert_zero_values(), selection_mask=expert_zero_selection())
    session.record_routed_bank(0, 1, expert_one_values())
    session.record_anchor_bank(0, anchor_values())
    session.end_batch()
    expert_zero = records[0].bank_accumulators[E0]
    assert expert_zero.first_active_ordinal.tolist() == [0, -1, 0, 2]
    assert expert_zero.last_active_ordinal.tolist() == [1, -1, 2, 2]
    assert expert_zero.histogram_bin_edges == (0.0, 0.5, 1.0, float("inf"))
    assert expert_zero.histogram_counts.tolist() == [[2, 1, 0], [3, 0, 0], [0, 1, 2], [2, 1, 0]]
    router = records[0].router_diagnostics[0]
    assert router.routing_counts.tolist() == [3, 2, 0]
    assert router.endpoint_occupancy.tolist() == [0, 0, 0]
    assert router.margin_count == 5


def test_diagnostic_nonfinite_policy_counts_without_crashing() -> None:
    records = []
    session = ObservationSession(fixture_topology(), nonfinite_policy="diagnostic", commit_sink=records.append)
    context = fixture_context()
    session.begin_batch(context)
    session.record_routing(0, fixture_routing())
    values = expert_zero_values()
    values[0, 0, 0] = np.nan
    session.record_routed_bank(0, 0, values, selection_mask=expert_zero_selection())
    session.record_routed_bank(0, 1, expert_one_values())
    session.record_anchor_bank(0, anchor_values())
    session.end_batch()
    assert records[0].bank_accumulators[E0].nonfinite_count.tolist() == [1, 0, 0, 0]


def test_denominator_identity_routed_opportunities_sum_to_layer_opportunities() -> None:
    records = []
    session = ObservationSession(fixture_topology(), commit_sink=records.append)
    run_fixture_batch(session)
    session.end_batch()
    record = records[0]
    routed_total = sum(
        record.bank_accumulators[bank].bank_opportunities for bank in (E0, E1, E2) if bank in record.bank_accumulators
    )
    assert routed_total == record.layer_opportunities[0] == 5


@pytest.mark.parametrize(
    "scope,expected", [("teacher_forced", 5), ("execution", 5), ("new_positions", 5), ("corpus_positions", 5)]
)
def test_generation_scopes_count_valid_rows_and_new_source_positions_once(scope: str, expected: int) -> None:
    records = []
    session = ObservationSession(fixture_topology(), commit_sink=records.append)
    positions = np.array([[0, 1, 2], [0, 1, -1]])
    origins = np.full((2, 3), "model", dtype="U7")
    context = BatchContext(
        batch_ordinal=0,
        sample_ids=("s0", "s1"),
        valid_mask=np.array([[True, True, True], [True, True, False]]),
        observe_mask=np.ones((2, 3), dtype=bool),
        scope=scope,
        original_positions=positions,
        token_origins=origins,
    )
    session.begin_batch(context)
    session.record_routing(0, fixture_routing())
    session.record_routed_bank(0, 0, expert_zero_values())
    session.record_routed_bank(0, 1, expert_one_values())
    session.record_anchor_bank(0, anchor_values())
    record = session.end_batch()
    assert record.layer_opportunities == {0: expected}
    assert record.scope == scope
    assert sum(record.bank_accumulators[bank].bank_opportunities for bank in (E0, E1)) == expected


def test_new_positions_scope_owns_prompt_once_across_forwards() -> None:
    records = []
    session = ObservationSession(fixture_topology(), commit_sink=records.append)
    for ordinal, positions in enumerate((np.array([[0, 1, 2]]), np.array([[0, 1, 2, 3]]))):
        valid = np.ones(positions.shape, dtype=bool)
        context = BatchContext(
            batch_ordinal=ordinal,
            sample_ids=("same-sample",),
            valid_mask=valid,
            observe_mask=valid.copy(),
            scope="new_positions",
            original_positions=positions,
        )
        session.begin_batch(context)
        routing = np.zeros(positions.shape, dtype=np.int64)
        session.record_routing(0, routing)
        session.record_routed_bank(0, 0, np.ones((*positions.shape, 4)))
        session.record_anchor_bank(0, np.ones((*positions.shape, 2)))
        record = session.end_batch()
        assert record.layer_opportunities == {0: (3 if ordinal == 0 else 1)}


def test_new_positions_scope_requires_position_metadata() -> None:
    session = ObservationSession(fixture_topology())
    context = BatchContext(
        batch_ordinal=0,
        sample_ids=("s0", "s1"),
        valid_mask=np.ones((2, 3), dtype=bool),
        observe_mask=np.ones((2, 3), dtype=bool),
        scope="new_positions",
    )
    with pytest.raises(ValueError, match="requires original_positions"):
        session.begin_batch(context)


def test_aborted_new_positions_batch_does_not_claim_positions() -> None:
    session = ObservationSession(fixture_topology())
    valid = np.ones((1, 2), dtype=bool)
    context = BatchContext(
        batch_ordinal=0,
        sample_ids=("s0",),
        valid_mask=valid,
        observe_mask=valid.copy(),
        scope="new_positions",
        original_positions=np.array([[0, 1]]),
    )
    session.begin_batch(context)
    session.abort_batch()
    retry = BatchContext(
        batch_ordinal=1,
        sample_ids=("s0",),
        valid_mask=valid,
        observe_mask=valid.copy(),
        scope="new_positions",
        original_positions=np.array([[0, 1]]),
    )
    session.begin_batch(retry)
    session.record_routing(0, np.zeros((1, 2), dtype=np.int64))
    session.record_routed_bank(0, 0, np.ones((1, 2, 4)))
    session.record_anchor_bank(0, np.ones((1, 2, 2)))
    assert session.end_batch().layer_opportunities == {0: 2}


def test_runtime_insertion_spans_and_origin_flags_are_retained() -> None:
    origins = np.full((2, 3), "model", dtype="U7")
    marked = mark_runtime_insertions(origins, ((0, 1, 3),))
    assert marked.tolist() == [["model", "runtime", "runtime"], ["model"] * 3]
    context = BatchContext(
        batch_ordinal=0,
        sample_ids=("s0", "s1"),
        valid_mask=np.ones((2, 3), dtype=bool),
        observe_mask=np.ones((2, 3), dtype=bool),
        token_origins=marked,
    )
    assert context.runtime_origin_mask().sum() == 2


def test_padding_and_unrouted_rows_never_change_counts() -> None:
    records = []
    session = ObservationSession(fixture_topology(), commit_sink=records.append)
    run_fixture_batch(session)
    session.end_batch()
    # Sentinel values (9.0, 7.0, 5.0) would appear if any unrouted or padded row were counted.
    for bank in (E0, E1, ANCHOR):
        accumulator = records[0].bank_accumulators[bank]
        assert np.nanmax(np.abs(np.where(np.isnan(accumulator.maximum), 0, accumulator.maximum))) < 5.0


def test_skipped_expert_with_eligible_rows_is_rejected() -> None:
    session = ObservationSession(fixture_topology())
    session.begin_batch(fixture_context())
    session.record_routing(0, fixture_routing())
    session.record_anchor_bank(0, anchor_values())
    session.record_routed_bank(0, 0, expert_zero_values())
    # expert 1 owns eligible rows but is not emitted
    with pytest.raises(MissingObservationError, match="layer:0/routed:1"):
        session.end_batch()
    assert session.state == "idle"


def test_missing_anchor_is_rejected() -> None:
    session = ObservationSession(fixture_topology())
    session.begin_batch(fixture_context())
    session.record_routing(0, fixture_routing())
    session.record_routed_bank(0, 0, expert_zero_values())
    session.record_routed_bank(0, 1, expert_one_values())
    with pytest.raises(MissingObservationError, match="layer:0/anchor"):
        session.end_batch()


def test_duplicate_emission_is_rejected() -> None:
    session = ObservationSession(fixture_topology())
    session.begin_batch(fixture_context())
    session.record_routing(0, fixture_routing())
    session.record_routed_bank(0, 0, expert_zero_values())
    with pytest.raises(DuplicateObservationError):
        session.record_routed_bank(0, 0, expert_zero_values())


def test_routed_bank_before_routing_is_illegal() -> None:
    session = ObservationSession(fixture_topology())
    session.begin_batch(fixture_context())
    with pytest.raises(IllegalTransitionError):
        session.record_routed_bank(0, 0, expert_zero_values())


def test_nonfinite_value_on_eligible_row_fails_but_on_padding_passes() -> None:
    session = ObservationSession(fixture_topology())
    session.begin_batch(fixture_context())
    session.record_routing(0, fixture_routing())
    bad = expert_zero_values()
    bad[0, 0, 1] = np.nan  # s0p0 is eligible for expert 0
    with pytest.raises(NonfiniteValueError):
        session.record_routed_bank(0, 0, bad)
    session.abort_batch()

    session.begin_batch(fixture_context())
    session.record_routing(0, fixture_routing())
    padded_only = expert_zero_values()
    padded_only[1, 2, :] = np.inf  # padding row s1p2: never eligible for expert 0
    session.record_routed_bank(0, 0, padded_only)
    session.record_routed_bank(0, 1, expert_one_values())
    session.record_anchor_bank(0, anchor_values())
    session.end_batch()


def test_abort_discards_batch_and_never_calls_sink() -> None:
    calls = []
    session = ObservationSession(fixture_topology(), commit_sink=calls.append)
    session.begin_batch(fixture_context())
    session.record_routing(0, fixture_routing())
    session.abort_batch()
    assert session.state == "idle"
    assert calls == []


def test_sink_failure_leaves_session_idle_and_propagates() -> None:
    def failing_sink(_record):
        raise OSError("disk full")

    session = ObservationSession(fixture_topology(), commit_sink=failing_sink)
    run_fixture_batch(session)
    with pytest.raises(OSError):
        session.end_batch()
    assert session.state == "idle"


def test_routing_index_outside_expert_range_is_rejected() -> None:
    session = ObservationSession(fixture_topology())
    session.begin_batch(fixture_context())
    bad_routing = fixture_routing()
    bad_routing[0, 0] = 3  # only experts 0..2 exist
    with pytest.raises(ValueError, match="outside"):
        session.record_routing(0, bad_routing)


def test_bank_identifiers_are_canonical() -> None:
    assert serialize_bank_identifier(2, BANK_KIND_ROUTED, 1) == "layer:2/routed:1"
    assert serialize_bank_identifier(2, BANK_KIND_ANCHOR, None) == "layer:2/anchor"
    with pytest.raises(ValueError):
        serialize_bank_identifier(2, BANK_KIND_ANCHOR, 0)
