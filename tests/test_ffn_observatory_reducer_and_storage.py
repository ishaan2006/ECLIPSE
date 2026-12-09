"""Reducer merge equivalence, quantization counters, overflow policy, and durable storage (F03, F06)."""

from __future__ import annotations

import sqlite3
import threading

import numpy as np
import pytest

from tests.test_ffn_observatory_fixture import (
    E0,
    E2,
    anchor_values,
    expert_one_values,
    expert_zero_selection,
    expert_zero_values,
    fixture_context,
    fixture_routing,
    fixture_topology,
)
from tools.ffn_observatory.aggregate import (
    INT64_MAXIMUM,
    BankAccumulator,
    QuantizationSpec,
    reduce_bank_observation,
    reduce_router_diagnostics,
)
from tools.ffn_observatory.identity import BANK_KIND_ROUTED, BankTopology, ModelTopology
from tools.ffn_observatory.session import BatchRecord, ObservationSession
from tools.ffn_observatory.storage import (
    BatchConflictError,
    IncompatibleSchemaError,
    RunNotWritableError,
    RunStore,
    TraceShardWriter,
    batch_payload_sha256,
)


def test_quantization_counters_match_hand_computed_boundary_and_saturation_cases() -> None:
    # Two neurons, four eligible rows. Codes are value * 64 with unsigned uint8 bounds [0, 255].
    final = np.array([[[0.0, 0.0]], [[255 / 64, 1.0]], [[0.25, 0.0]], [[0.0, 0.0]]])
    masked = np.array([[[0.005, 0.0]], [[5.0, 1.0]], [[0.25, 0.0]], [[0.0, 0.0]]])
    pre_clamp = np.array([[[0.32, 0.0]], [[320.0, 64.0]], [[16.0, 0.0]], [[0.0, 0.0]]])
    eligible = np.ones((4, 1), dtype=bool)
    quantization = QuantizationSpec(scale=64.0, code_minimum=0, code_maximum=255)
    # Shape [B, T, N] with B=4, T=1 is what the reducer expects.
    final = final.reshape(4, 1, 2)
    masked = masked.reshape(4, 1, 2)
    pre_clamp = pre_clamp.reshape(4, 1, 2)
    accumulator = reduce_bank_observation(
        final,
        eligible,
        bank_identifier="layer:0/routed:0",
        epsilon=0.0,
        quantization=quantization,
        stage_values={"masked": masked, "pre_clamp_codes": pre_clamp},
    )
    counts = accumulator.optional_counts
    assert counts["masked_nonzero_count"].tolist() == [3, 1]
    assert counts["quantization_zero_count"].tolist() == [1, 0]
    assert counts["saturation_count"].tolist() == [1, 0]
    assert counts["boundary_count"].tolist() == [3, 3]
    assert "selected_count" not in counts  # no selection captured
    assert "pre_mask_nonzero_count" not in counts  # pre-mask stage not captured
    assert accumulator.activation_count.tolist() == [2, 1]


def test_unquantized_bank_reports_quantization_counters_as_unavailable() -> None:
    values = np.array([[[0.0, 1.0]]])
    accumulator = reduce_bank_observation(
        values, np.ones((1, 1), dtype=bool), bank_identifier="layer:0/anchor", epsilon=0.0
    )
    assert accumulator.optional_counts == {}
    assert accumulator.available_optional_counts == ()


def test_pre_clamp_without_quantization_is_rejected() -> None:
    with pytest.raises(ValueError, match="without quantization"):
        reduce_bank_observation(
            np.zeros((1, 1, 1)),
            np.ones((1, 1), dtype=bool),
            bank_identifier="layer:0/anchor",
            epsilon=0.0,
            stage_values={"pre_clamp_codes": np.zeros((1, 1, 1))},
        )


def test_epsilon_changes_activity_but_not_finite_counts() -> None:
    values = np.array([[[0.001, -0.5, 0.0]]])
    eligible = np.ones((1, 1), dtype=bool)
    strict = reduce_bank_observation(values, eligible, bank_identifier="b", epsilon=0.0)
    loose = reduce_bank_observation(values, eligible, bank_identifier="b", epsilon=0.01)
    assert strict.activation_count.tolist() == [1, 1, 0]
    assert loose.activation_count.tolist() == [0, 1, 0]
    assert strict.finite_count.tolist() == loose.finite_count.tolist() == [1, 1, 1]


def random_fixture(seed: int) -> tuple[np.ndarray, np.ndarray]:
    generator = np.random.default_rng(seed)
    values = generator.normal(size=(6, 5, 4))
    values[generator.random(values.shape) < 0.3] = 0.0
    eligible = generator.random((6, 5)) < 0.7
    return values, eligible


def test_arbitrary_batch_splits_merge_to_identical_integer_counts() -> None:
    values, eligible = random_fixture(seed=7)
    whole = reduce_bank_observation(values, eligible, bank_identifier="b", epsilon=0.0)

    first_half = reduce_bank_observation(values[:2], eligible[:2], bank_identifier="b", epsilon=0.0)
    second_half = reduce_bank_observation(values[2:], eligible[2:], bank_identifier="b", epsilon=0.0)
    merged = first_half.merge(second_half)

    for name in ("finite_count", "activation_count", "positive_count", "negative_count", "zero_count"):
        assert getattr(merged, name).tolist() == getattr(whole, name).tolist(), name
    assert merged.bank_opportunities == whole.bank_opportunities

    np.testing.assert_allclose(merged.mean, whole.mean, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(merged.m2, whole.m2, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(merged.sum_abs, whole.sum_abs, rtol=1e-12)


def test_merge_is_order_independent_for_counts_and_moments() -> None:
    values, eligible = random_fixture(seed=11)
    parts = [
        reduce_bank_observation(values[index : index + 2], eligible[index : index + 2], bank_identifier="b", epsilon=0.0)
        for index in range(0, 6, 2)
    ]
    forward = parts[0].merge(parts[1]).merge(parts[2])
    backward = parts[2].merge(parts[1]).merge(parts[0])
    assert forward.activation_count.tolist() == backward.activation_count.tolist()
    np.testing.assert_allclose(forward.mean, backward.mean, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(forward.m2, backward.m2, rtol=1e-10, atol=1e-12)


def test_empty_side_of_merge_keeps_null_moments_null() -> None:
    empty = BankAccumulator.empty("b", 2, 0.0, None)
    values = np.array([[[1.0, 2.0]]])
    single = reduce_bank_observation(values, np.ones((1, 1), dtype=bool), bank_identifier="b", epsilon=0.0)
    merged = empty.merge(single)
    assert merged.mean.tolist() == [1.0, 2.0]
    nothing = empty.merge(BankAccumulator.empty("b", 2, 0.0, None))
    assert np.isnan(nothing.mean).all()
    assert np.isnan(nothing.minimum).all()


def test_int64_overflow_raises_instead_of_wrapping() -> None:
    near_limit = BankAccumulator.empty("b", 1, 0.0, None)
    near_limit.activation_count[0] = INT64_MAXIMUM
    near_limit.finite_count[0] = 1
    other = BankAccumulator.empty("b", 1, 0.0, None)
    other.activation_count[0] = 1
    with pytest.raises(OverflowError):
        near_limit.merge(other)


def test_merge_rejects_mismatched_epsilon_and_quantization() -> None:
    a = BankAccumulator.empty("b", 1, 0.0, None)
    b = BankAccumulator.empty("b", 1, 0.01, None)
    with pytest.raises(ValueError, match="epsilon"):
        a.merge(b)
    c = BankAccumulator.empty("b", 1, 0.0, QuantizationSpec(scale=64.0, code_minimum=0, code_maximum=255))
    with pytest.raises(ValueError, match="quantization"):
        a.merge(c)


def test_ordinals_histograms_and_diagnostic_nonfinite_values() -> None:
    edges = (0.0, 1.0, 2.0, float("inf"))
    values = np.array([[[0.0, np.nan]], [[-1.5, np.inf]], [[2.5, 0.0]]])
    eligible = np.ones((3, 1), dtype=bool)
    ordinals = np.array([[10], [11], [12]], dtype=np.int64)
    with pytest.raises(ValueError, match="allow_nonfinite"):
        reduce_bank_observation(values, eligible, bank_identifier="b", epsilon=0.0)
    whole = reduce_bank_observation(
        values, eligible, bank_identifier="b", epsilon=0.0, observation_ordinals=ordinals,
        histogram_bin_edges=edges, allow_nonfinite=True,
    )
    assert whole.first_active_ordinal.tolist() == [11, -1]
    assert whole.last_active_ordinal.tolist() == [12, -1]
    assert whole.nonfinite_count.tolist() == [0, 2]
    assert whole.histogram_counts.tolist() == [[1, 1, 1], [1, 0, 0]]
    left = reduce_bank_observation(
        values[:1], eligible[:1], bank_identifier="b", epsilon=0.0, observation_ordinals=ordinals[:1],
        histogram_bin_edges=edges, allow_nonfinite=True,
    )
    right = reduce_bank_observation(
        values[1:], eligible[1:], bank_identifier="b", epsilon=0.0, observation_ordinals=ordinals[1:],
        histogram_bin_edges=edges, allow_nonfinite=True,
    )
    merged = left.merge(right)
    assert merged.first_active_ordinal.tolist() == whole.first_active_ordinal.tolist()
    assert merged.last_active_ordinal.tolist() == whole.last_active_ordinal.tolist()
    assert merged.histogram_counts.tolist() == whole.histogram_counts.tolist()


def test_router_diagnostics_entropy_margin_moments_endpoints_and_merge() -> None:
    indices = np.array([[0, 1], [0, 2]], dtype=np.int64)
    logits = np.array([[[4.0, 2.0, 0.0], [1.0, 3.0, 2.0]], [[2.0, 1.0, 0.0], [0.0, 0.0, 5.0]]])
    all_rows = reduce_router_diagnostics(indices, 3, router_logits=logits)
    assert all_rows.routing_counts.tolist() == [2, 1, 1]
    assert all_rows.endpoint_occupancy.tolist() == [0, 0, 0]
    assert all_rows.entropy == pytest.approx(-(0.5 * np.log(0.5) + 2 * 0.25 * np.log(0.25)))
    assert all_rows.margin_mean == pytest.approx(2.25)
    assert all_rows.margin_m2 == pytest.approx(10.75)
    first = reduce_router_diagnostics(indices[:1], 3, router_logits=logits[:1])
    second = reduce_router_diagnostics(indices[1:], 3, router_logits=logits[1:])
    merged = first.merge(second)
    assert merged.routing_counts.tolist() == all_rows.routing_counts.tolist()
    assert merged.margin_mean == pytest.approx(all_rows.margin_mean)
    assert merged.margin_m2 == pytest.approx(all_rows.margin_m2)


# storage

def _record_for_fixture(batch_ordinal: int) -> BatchRecord:
    records: list[BatchRecord] = []
    session = ObservationSession(fixture_topology(), commit_sink=records.append)
    session.begin_batch(fixture_context(batch_ordinal=batch_ordinal))
    session.record_routing(0, fixture_routing())
    session.record_routed_bank(0, 0, expert_zero_values(), selection_mask=expert_zero_selection())
    session.record_routed_bank(0, 1, expert_one_values())
    session.record_anchor_bank(0, anchor_values())
    session.end_batch()
    return records[0]


def _create_store(tmp_path, fault_hook=None) -> RunStore:
    manifest = {"run_id": "test-run", "topology_summary": {"bank_count": 4}}
    return RunStore.create(
        tmp_path / "run",
        fixture_topology(),
        epsilon=0.0,
        manifest=manifest,
        fault_hook=fault_hook,
    )


def test_committed_batch_reloads_with_exact_counts(tmp_path) -> None:
    store = _create_store(tmp_path)
    record = _record_for_fixture(0)
    assert store.commit_batch(record) == "committed"
    store.close()

    reopened = RunStore.open(tmp_path / "run")
    try:
        assert reopened.committed_batch_count() == 1
        assert reopened.layer_opportunities() == {0: 5}
        restored = reopened.read_bank_accumulator(E0)
        original = record.bank_accumulators[E0]
        assert restored.activation_count.tolist() == original.activation_count.tolist()
        assert restored.optional_counts["selected_count"].tolist() == [2, 3, 3, 1]
        assert restored.bank_opportunities == 3
        np.testing.assert_allclose(restored.mean, original.mean)
        assert restored.optional_counts.keys() == {"selected_count"}
    finally:
        reopened.close()


def test_duplicate_batch_with_identical_payload_is_ignored(tmp_path) -> None:
    store = _create_store(tmp_path)
    record = _record_for_fixture(0)
    assert store.commit_batch(record) == "committed"
    before = store.read_bank_accumulator(E0).activation_count.tolist()
    assert store.commit_batch(record) == "duplicate_ignored"
    assert store.read_bank_accumulator(E0).activation_count.tolist() == before
    assert store.committed_batch_count() == 1
    store.close()


def test_duplicate_batch_with_different_payload_conflicts(tmp_path) -> None:
    store = _create_store(tmp_path)
    store.commit_batch(_record_for_fixture(0))
    altered = _record_for_fixture(0)
    altered.bank_accumulators[E0].activation_count[0] += 1
    assert batch_payload_sha256(altered) != batch_payload_sha256(_record_for_fixture(0))
    with pytest.raises(BatchConflictError):
        store.commit_batch(altered)
    store.close()


def test_injected_failure_before_commit_rolls_back_every_bank(tmp_path) -> None:
    class Injected(RuntimeError):
        pass

    def fail_before_commit(point: str) -> None:
        if point == "before_commit":
            raise Injected("simulated crash window")

    store = _create_store(tmp_path, fault_hook=fail_before_commit)
    with pytest.raises(Injected):
        store.commit_batch(_record_for_fixture(0))
    store.close()

    reopened = RunStore.open(tmp_path / "run")
    try:
        assert reopened.committed_batch_count() == 0
        assert reopened.layer_opportunities() == {0: 0}
        assert reopened.read_bank_accumulator(E0).activation_count.tolist() == [0, 0, 0, 0]
        assert reopened.read_bank_accumulator(E0).bank_opportunities == 0
        assert reopened.run_status() == "running"
    finally:
        reopened.close()


def test_injected_failure_mid_merge_leaves_no_partial_bank_state(tmp_path) -> None:
    def fail_after_first_bank(point: str) -> None:
        if point.startswith("after_merge:"):
            raise RuntimeError("crash between bank merges")

    store = _create_store(tmp_path, fault_hook=fail_after_first_bank)
    with pytest.raises(RuntimeError):
        store.commit_batch(_record_for_fixture(0))
    store.close()

    reopened = RunStore.open(tmp_path / "run")
    try:
        for bank in ("layer:0/anchor", E0, "layer:0/routed:1"):
            assert reopened.read_bank_accumulator(bank).bank_opportunities == 0
    finally:
        reopened.close()


def test_finished_run_refuses_new_batches(tmp_path) -> None:
    store = _create_store(tmp_path)
    store.finish("completed", {})
    with pytest.raises(RunNotWritableError):
        store.commit_batch(_record_for_fixture(0))
    store.close()


def test_read_only_open_rejects_writes(tmp_path) -> None:
    store = _create_store(tmp_path)
    store.close()
    reader = RunStore.open(tmp_path / "run")
    try:
        with pytest.raises(sqlite3.OperationalError):
            reader._connection.execute("DELETE FROM runs")
    finally:
        reader.close()


def test_incompatible_schema_version_is_rejected(tmp_path) -> None:
    store = _create_store(tmp_path)
    store._connection.execute("UPDATE runs SET schema_version = 99")
    store.close()
    with pytest.raises(IncompatibleSchemaError):
        RunStore.open(tmp_path / "run")


def test_refuses_to_overwrite_existing_run_directory(tmp_path) -> None:
    store = _create_store(tmp_path)
    store.close()
    with pytest.raises(FileExistsError):
        _create_store(tmp_path)


def test_bank_identity_survives_reload(tmp_path) -> None:
    store = _create_store(tmp_path)
    store.close()
    reopened = RunStore.open(tmp_path / "run")
    try:
        banks = {bank.bank_identifier: bank for bank in reopened.bank_rows()}
        assert banks[E0] == BankTopology(E0, 0, BANK_KIND_ROUTED, 0, 4)
    finally:
        reopened.close()


def test_topology_fingerprint_is_stable() -> None:
    topology = fixture_topology()
    assert topology.topology_sha256() == ModelTopology(
        model_fingerprint="fixture-fp", banks=topology.banks
    ).topology_sha256()


def test_unobserved_expert_has_null_conditional_rate_and_true_zero_global_rate(tmp_path) -> None:
    """Denominator rule: a bank with zero opportunities reports a null conditional rate, never 0%."""
    from tools.ffn_observatory.export import _rate, bank_neuron_records, find_bank

    assert _rate(0, 0) is None
    assert _rate(3, 0) is None
    assert _rate(2, 4) == 0.5

    store = _create_store(tmp_path)
    store.commit_batch(_record_for_fixture(0))
    store.close()
    reopened = RunStore.open(tmp_path / "run")
    try:
        manifest = {**reopened.read_manifest(), "result_label": "[host]", "scope": "fixture"}
        unobserved = find_bank(reopened, E2)
        for record in bank_neuron_records(reopened, unobserved, manifest):
            assert record["bank_opportunities"] == 0
            assert record["conditional_rate"] is None  # not observed: never 0%
            assert record["activation_count"] == 0
            assert record["global_rate"] == 0.0  # layer had 5 observed rows, none activated in this bank
        observed = bank_neuron_records(reopened, find_bank(reopened, E0), manifest)
        assert observed[0]["conditional_rate"] == 2 / 3
        assert observed[0]["global_rate"] == 2 / 5
    finally:
        reopened.close()


def test_stage_capability_cannot_change_within_a_run(tmp_path) -> None:
    """Once a bank's stage capabilities are fixed by its first commit, a later batch cannot drop them."""
    store = _create_store(tmp_path)
    store.commit_batch(_record_for_fixture(0))  # bank E0 captured selection

    later = _record_for_fixture(1)
    stripped = later.bank_accumulators[E0]
    stripped.optional_counts.pop("selected_count")
    with pytest.raises(BatchConflictError, match="capabilities"):
        store.commit_batch(later)
    assert store.committed_batch_count() == 1
    store.close()


def test_parquet_shard_atomic_registration_reload_and_trace_batch_dedup(tmp_path) -> None:
    import pyarrow.parquet as pq

    store = _create_store(tmp_path)
    record = _record_for_fixture(0)
    assert store.commit_batch(record) == "committed"
    assert store.commit_batch(record) == "duplicate_ignored"
    writer = TraceShardWriter(store)
    writer.enqueue([{"batch_ordinal": 0, "sample_id": "s0", "value": 1.25}])
    writer.close()
    shard = store.trace_shards()[0]
    path = store.run_directory / shard["relative_path"]
    assert path.name == "part-000001.parquet"
    assert not list(path.parent.glob("*.tmp"))
    assert pq.read_table(path).to_pylist() == [{"batch_ordinal": 0, "sample_id": "s0", "value": 1.25}]
    store.close()

    reader = RunStore.open(tmp_path / "run")
    try:
        assert reader.trace_shards()[0]["sha256"] == shard["sha256"]
        assert reader.committed_batch_count() == 1
    finally:
        reader.close()


def test_orphan_and_corrupt_trace_shards_are_quarantined(tmp_path) -> None:
    store = _create_store(tmp_path)
    writer = TraceShardWriter(store)
    writer.enqueue([{"value": 3}])
    writer.close()
    shard = store.run_directory / store.trace_shards()[0]["relative_path"]
    orphan = store.run_directory / "trace" / "part-999999.parquet"
    orphan.write_bytes(b"unregistered")
    shard.write_bytes(b"corrupt")
    store.close()

    writable = RunStore.open(tmp_path / "run", read_only=False)
    try:
        quarantined = list((tmp_path / "run" / "trace" / "quarantine").glob("*.orphan"))
        assert len(quarantined) == 2
        assert writable._connection.execute(
            "SELECT status FROM trace_shards WHERE shard_id = 1"
        ).fetchone()[0] == "corrupt"
        assert writable.trace_shards() == []
    finally:
        writable.close()


def test_trace_queue_applies_backpressure_when_at_capacity(tmp_path) -> None:
    store = _create_store(tmp_path)
    writer = TraceShardWriter(store, queue_capacity=1)
    started = threading.Event()
    release = threading.Event()
    original = writer._write_shard

    def blocked(table):
        started.set()
        assert release.wait(timeout=5)
        original(table)

    writer._write_shard = blocked
    writer.enqueue([{"value": 1}])
    assert started.wait(timeout=5)
    writer.enqueue([{"value": 2}])
    finished = threading.Event()
    producer = threading.Thread(target=lambda: (writer.enqueue([{"value": 3}]), finished.set()))
    producer.start()
    assert not finished.wait(timeout=0.05)
    release.set()
    producer.join(timeout=5)
    assert finished.is_set()
    writer.close()
    assert len(store.trace_shards()) == 3
    store.close()
