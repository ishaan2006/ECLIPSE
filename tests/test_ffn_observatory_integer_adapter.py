"""Synthetic [host-int] adapter behavior and durable observation coverage."""

import json

import numpy as np
import pytest

from tools.ffn_observatory.adapters import get_adapter
from tools.ffn_observatory.adapters import stage3_integer as integer
from tools.ffn_observatory.context import BatchContext
from tools.ffn_observatory.pipeline import inspect_pipeline
from tools.ffn_observatory.session import ObservationSession
from tools.ffn_observatory.storage import RunStore


def _observed_store(tmp_path):
    topology = integer.build_topology(layers=1, experts=2, hidden_units=4, model_fingerprint="synthetic")
    manifest = {"run_id": "integer-fixture", "topology_summary": topology.to_dict(),
                "result_label": "[host-int]", "adapter": integer.capability_summary()}
    store = RunStore.create(tmp_path / "run", topology, epsilon=0, manifest=manifest)
    session = ObservationSession(topology, commit_sink=store.commit_batch)
    context = BatchContext(
        batch_ordinal=0, sample_ids=("selected",),
        valid_mask=np.array([[True, False]]), observe_mask=np.ones((1, 2), dtype=bool),
        token_ids=np.array([[3, 0]]),
    )
    session.begin_batch(context)
    session.record_routing(0, np.array([[1, 0]]))
    # Expert 0 was computed across the tensor but has no eligible rows.
    session.record_routed_bank(0, 0, np.zeros((1, 2, 4), dtype=np.uint8))
    # Four independently hand-computable codes: active, exact zero, active, active.
    session.record_routed_bank(0, 1, np.array([[[64, 0, 128, 255], [1, 1, 1, 1]]], dtype=np.uint8))
    session.end_batch()
    store.finish("completed", {})
    return store


def test_integer_adapter_counts_hand_computed_codes_and_persists(tmp_path):
    store = _observed_store(tmp_path)
    row = store._connection.execute(
        "SELECT activation_count, finite_count, zero_count FROM neuron_stats "
        "WHERE bank_identifier = ? AND neuron_index = ?", ("layer:0/routed:1", 0),
    ).fetchone()
    assert row == (1, 1, 0)  # exact zero remains separately represented by neuron 1
    zero_row = store._connection.execute(
        "SELECT activation_count, finite_count, zero_count FROM neuron_stats "
        "WHERE bank_identifier = ? AND neuron_index = ?", ("layer:0/routed:1", 1),
    ).fetchone()
    assert zero_row == (0, 1, 1)
    assert store._connection.execute("SELECT bank_opportunities FROM banks WHERE bank_identifier = ?",
                                     ("layer:0/routed:1",)).fetchone()[0] == 1
    assert store._connection.execute("SELECT opportunities FROM layer_stats WHERE layer_index = 0").fetchone()[0] == 1
    unvisited = store._connection.execute(
        "SELECT bank_opportunities FROM banks WHERE bank_identifier = ?", ("layer:0/routed:0",)
    ).fetchone()[0]
    moments = store._connection.execute(
        "SELECT finite_count, mean, minimum, maximum FROM neuron_stats "
        "WHERE bank_identifier = ? AND neuron_index = 0", ("layer:0/routed:0",),
    ).fetchone()
    assert unvisited == 0
    assert moments == (0, None, None, None)  # missing observation remains null, unlike the real zero code above
    store.close()
    reopened = RunStore.open(tmp_path / "run")
    assert reopened._connection.execute("SELECT status FROM runs").fetchone()[0] == "completed"
    assert json.loads((tmp_path / "run" / "manifest.json").read_text())["result_label"] == "[host-int]"
    reopened.close()


def test_integer_adapter_descriptor_and_unsupported_stage_are_explicit():
    assert get_adapter("stage3-integer") is integer
    descriptors = integer.stage_descriptors()
    quantized = next(item for item in descriptors if item["stage_id"] == "quantized_uint8")
    assert (quantized["dtype"], quantized["scale"], quantized["zero_point"], quantized["signed"]) == (
        "uint8", 1 / 64, 0, False)
    report = inspect_pipeline(
        {"quantized_uint8": {"raw_value": 1, "dtype": "uint8", "scale": 1 / 64}},
        adapter_id="stage3-integer", bank_kind="routed",
    )
    assert next(stage for stage in report["stages"] if stage["stage_id"] == "relu_squared_pre_quantization")["status"] == "unavailable"
    with pytest.raises(ValueError, match="unsupported"):
        integer.validate_stage_trace({"attention": [1, 2]})
    assert integer.capability_summary()["unsupported_capabilities"]


def test_integer_topology_rejects_missing_or_invalid_dimensions():
    with pytest.raises(ValueError, match="experts"):
        integer.build_topology(layers=1, experts=0, hidden_units=4, model_fingerprint="x")
    with pytest.raises(ValueError, match="unsupported adapter"):
        get_adapter("primitive-ops-are-not-an-adapter")
