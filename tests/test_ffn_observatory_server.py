"""Database-backed tests for the F08 read-only run inspector API."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
from http.client import HTTPConnection
from pathlib import Path

import numpy as np
import pytest

from tools.ffn_observatory.context import BatchContext
from tools.ffn_observatory.identity import BANK_KIND_ROUTED, BankTopology, ModelTopology
from tools.ffn_observatory.server import create_server
from tools.ffn_observatory.session import ObservationSession
from tools.ffn_observatory.storage import DATABASE_FILE_NAME, RunStore


def _make_run(run_root: Path) -> Path:
    run_directory = run_root / "fixture-run"
    topology = ModelTopology("fixture-model-fingerprint", (BankTopology("layer:0/routed:0", 0, BANK_KIND_ROUTED, 0, 2),))
    manifest = {
        "run_id": "fixture-run",
        "status": "running",
        "result_label": "[host]",
        "scope": "synthetic_test",
        "created_at_utc": "2026-11-12T12:00:00+00:00",
        "topology_sha256": topology.topology_sha256(),
        "topology_summary": {"bank_count": 1, "layers": [0]},
        "provenance": {"config_sha256": "a" * 64, "checkpoint_sha256": "b" * 64},
    }
    store = RunStore.create(run_directory, topology, epsilon=0.0, manifest=manifest)
    session = ObservationSession(topology, epsilon=0.0, commit_sink=store.commit_batch)
    context = BatchContext(
        batch_ordinal=0,
        sample_ids=("sample-0", "sample-1"),
        valid_mask=np.array([[True, True], [True, False]]),
        observe_mask=np.ones((2, 2), dtype=bool),
    )
    session.begin_batch(context)
    session.record_routing(0, np.zeros((2, 2), dtype=np.int64))
    session.record_routed_bank(0, 0, np.array([[[1.5, 0.0], [-2.0, 3.0]], [[0.0, 0.0], [99.0, 99.0]]]))
    session.end_batch()
    store.finish("completed", {"processed_batches": 1, "committed_batches": 1})
    store.close()
    return run_directory


@pytest.fixture
def api_server(tmp_path: Path):
    run_directory = _make_run(tmp_path / "runs")
    server = create_server(run_directory.parent, port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server, run_directory
    finally:
        server.shutdown()
        thread.join(timeout=2)
        server.server_close()


def _get(server, route: str) -> tuple[int, dict | list]:
    connection = HTTPConnection("127.0.0.1", server.server_port, timeout=3)
    connection.request("GET", route)
    response = connection.getresponse()
    payload = json.loads(response.read())
    connection.close()
    return response.status, payload


def test_health_and_run_listing_include_run_metadata_and_fingerprints(api_server) -> None:
    server, _ = api_server
    status, health = _get(server, "/api/health")
    assert status == 200
    assert health == {"status": "ok", "read_only": True}

    status, runs = _get(server, "/api/runs")
    assert status == 200
    assert len(runs) == 1
    assert runs[0]["run_id"] == "fixture-run"
    assert runs[0]["status"] == "completed"
    assert runs[0]["result_label"] == "[host]"
    assert runs[0]["created_at_utc"] == "2026-11-12T12:00:00+00:00"
    assert runs[0]["config_sha256"] == "a" * 64
    assert runs[0]["checkpoint_sha256"] == "b" * 64
    assert runs[0]["topology_sha256"]
    assert runs[0]["committed_batches"] == 1


def test_run_details_list_topology_banks_and_opportunities(api_server) -> None:
    server, _ = api_server
    status, details = _get(server, "/api/runs/fixture-run")
    assert status == 200
    assert details["run_id"] == "fixture-run"
    assert details["topology"] == [
        {
            "bank_identifier": "layer:0/routed:0",
            "layer_index": 0,
            "bank_kind": "routed",
            "expert_index": 0,
            "neuron_count": 2,
        }
    ]
    assert details["layer_opportunities"] == {"0": "3"}
    assert details["banks"] == [
        {
            "bank_identifier": "layer:0/routed:0",
            "layer_index": 0,
            "bank_kind": "routed",
            "expert_index": 0,
            "neuron_count": 2,
            "bank_opportunities": "3",
            "stage_capabilities": [],
            "quantization": None,
        }
    ]


def test_bank_statistics_neurons_moments_and_counters_match_store(api_server) -> None:
    server, run_directory = api_server
    status, result = _get(server, "/api/runs/fixture-run/banks/layer%3A0%2Frouted%3A0")
    assert status == 200
    assert result["bank_opportunities"] == "3"
    assert result["layer_opportunities"] == "3"
    assert [neuron["activation_count"] for neuron in result["neurons"]] == ["2", "1"]
    assert [neuron["finite_count"] for neuron in result["neurons"]] == ["3", "3"]
    assert [neuron["zero_count"] for neuron in result["neurons"]] == ["1", "2"]
    assert result["neurons"][0]["mean"] == pytest.approx(-1 / 6)
    assert result["neurons"][0]["m2"] == pytest.approx(37 / 6)
    assert result["neurons"][0]["selected_count"] is None
    assert result["neurons"][0]["quantization_zero_count"] is None

    store = RunStore.open(run_directory)
    try:
        accumulator = store.read_bank_accumulator("layer:0/routed:0")
        assert result["neurons"][0]["activation_count"] == str(int(accumulator.activation_count[0]))
        assert result["neurons"][0]["mean"] == pytest.approx(float(accumulator.mean[0]))
    finally:
        store.close()


def test_unknown_run_and_bank_return_not_found(api_server) -> None:
    server, _ = api_server
    assert _get(server, "/api/runs/missing")[0] == 404
    assert _get(server, "/api/runs/fixture-run/banks/layer%3A7%2Frouted%3A0")[0] == 404


def test_api_database_open_is_immutable_and_file_bytes_do_not_change(api_server) -> None:
    server, run_directory = api_server
    database_path = run_directory / DATABASE_FILE_NAME
    before = hashlib.sha256(database_path.read_bytes()).hexdigest()
    assert _get(server, "/api/runs/fixture-run/banks/layer%3A0%2Frouted%3A0")[0] == 200
    connection = sqlite3.connect(f"file:{database_path.resolve()}?mode=ro&immutable=1", uri=True)
    with pytest.raises(sqlite3.OperationalError, match="readonly"):
        connection.execute("UPDATE runs SET status = 'failed'")
    connection.close()
    assert hashlib.sha256(database_path.read_bytes()).hexdigest() == before


def test_pipeline_route_returns_recorded_and_unavailable_stages(api_server) -> None:
    server, run_directory = api_server
    # Write a fixture stage trace into the run directory
    trace_data = [
        {
            "observation_id": "sample:0/token:0",
            "bank_id": "layer:0/routed:0",
            "neuron_index": 0,
            "stages": {
                "up_proj": {"raw_value": 3.0, "dtype": "float32"},
                "relu_squared": {"raw_value": 9.0, "dtype": "float32"},
                "top_k_selected": {"raw_value": 1, "selected": True},
                "masked": {"raw_value": 9.0, "mask_decision": "kept"},
                "rounded_pre_clamp": {"raw_value": 9, "scale": 64},
                "clamped": {"raw_value": 9, "limits": [0, 255]},
                "decoded_input": {"raw_value": 9, "decoded_value": 9 / 64},
            },
        }
    ]
    (run_directory / "stage_traces.json").write_text(json.dumps(trace_data), encoding="utf-8")

    # 1. Available recorded observation
    status, payload = _get(
        server,
        "/api/v1/runs/fixture-run/pipeline?observation_id=sample%3A0%2Ftoken%3A0&bank=layer%3A0%2Frouted%3A0&neuron=0",
    )
    assert status == 200
    assert payload["observation_id"] == "sample:0/token:0"
    assert payload["bank_id"] == "layer:0/routed:0"
    assert payload["neuron_index"] == 0
    stages = {s["stage_id"]: s for s in payload["stages"]}
    assert stages["relu_squared"]["status"] == "available"
    assert stages["relu_squared"]["raw_value"] == 9.0

    # 2. Unrecorded observation returns unavailable reason
    status, payload = _get(
        server,
        "/api/v1/runs/fixture-run/pipeline?observation_id=sample%3Amissing&bank=layer%3A0%2Frouted%3A0&neuron=0",
    )
    assert status == 200
    assert payload["status"] == "unavailable"
    assert "not recorded" in payload["reason"]

    # 3. Missing params -> 400
    status, _ = _get(server, "/api/v1/runs/fixture-run/pipeline?bank=layer%3A0%2Frouted%3A0")
    assert status == 400


def test_playback_samples_and_frames_routes(api_server) -> None:
    server, run_directory = api_server
    playback_data = {
        "samples": {
            "sample-0": {"token_ids": [10, 11, 12], "target_token_ids": [11, 12, 13]},
        },
        "frames": [
            {
                "sample_id": "sample-0",
                "bank_id": "layer:0/routed:0",
                "position": 0,
                "values": [0.0, 2.5],
                "selected_mask": [True, True],
                "expert_choice": 0,
                "observation_mask": True,
                "routed": True,
                "complete": True,
            },
            {
                "sample_id": "sample-0",
                "bank_id": "layer:0/routed:0",
                "position": 1,
                "values": [1.5, 0.0],
                "selected_mask": [True, True],
                "expert_choice": 0,
                "observation_mask": True,
                "routed": True,
                "complete": True,
            },
        ],
    }
    (run_directory / "playback_data.json").write_text(json.dumps(playback_data), encoding="utf-8")

    # 1. Samples listing
    status, samples = _get(server, "/api/v1/runs/fixture-run/samples")
    assert status == 200
    assert len(samples) == 1
    assert samples[0]["sample_id"] == "sample-0"
    assert samples[0]["token_count"] == 3

    # 2. Frames endpoint
    status, payload = _get(server, "/api/v1/runs/fixture-run/samples/sample-0/frames?bank=layer%3A0%2Frouted%3A0&limit=2")
    assert status == 200
    assert payload["sample_id"] == "sample-0"
    assert len(payload["frames"]) == 2
    assert payload["frames"][0]["position"] == 0
    assert payload["frames"][0]["token_id"] == 10
    assert payload["frames"][0]["predicted_next_token_id"] == 11
    assert payload["frames"][0]["neuron_values"] == [0.0, 2.5]
    assert payload["frames"][0]["cumulative_activation_counts"] == [0, 1]

    # 3. Missing sample returns 404
    status, _ = _get(server, "/api/v1/runs/fixture-run/samples/missing/frames?bank=layer%3A0%2Frouted%3A0")
    assert status == 404

    # 4. Missing bank parameter returns 400
    status, _ = _get(server, "/api/v1/runs/fixture-run/samples/sample-0/frames")
    assert status == 400


def test_prompt_comparison_route(api_server) -> None:
    server, run_directory = api_server
    # Ensure playback data exists
    playback_data = {
        "samples": {
            "sample-0": {"token_ids": [10, 20], "target_token_ids": [20, 30]},
            "sample-1": {"token_ids": [10, 99, 20], "target_token_ids": [99, 20, 30]},
        },
        "frames": [
            {"sample_id": "sample-0", "bank_id": "layer:0/routed:0", "position": 0, "values": [1.0], "selected_mask": [True], "expert_choice": 0, "observation_mask": True, "routed": True, "complete": True},
            {"sample_id": "sample-0", "bank_id": "layer:0/routed:0", "position": 1, "values": [2.0], "selected_mask": [True], "expert_choice": 0, "observation_mask": True, "routed": True, "complete": True},
            {"sample_id": "sample-1", "bank_id": "layer:0/routed:0", "position": 0, "values": [1.5], "selected_mask": [True], "expert_choice": 0, "observation_mask": True, "routed": True, "complete": True},
            {"sample_id": "sample-1", "bank_id": "layer:0/routed:0", "position": 1, "values": [0.0], "selected_mask": [True], "expert_choice": 0, "observation_mask": True, "routed": True, "complete": True},
            {"sample_id": "sample-1", "bank_id": "layer:0/routed:0", "position": 2, "values": [4.0], "selected_mask": [True], "expert_choice": 0, "observation_mask": True, "routed": True, "complete": True},
        ],
    }
    (run_directory / "playback_data.json").write_text(json.dumps(playback_data), encoding="utf-8")

    # 1. Successful comparison
    status, payload = _get(
        server,
        "/api/v1/comparisons/prompt?left_run=fixture-run&left_sample=sample-0&right_run=fixture-run&right_sample=sample-1&bank=layer%3A0%2Frouted%3A0",
    )
    assert status == 200
    assert payload["left_run_id"] == "fixture-run"
    assert payload["right_run_id"] == "fixture-run"
    assert payload["compatibility"]["compatible"] is True
    assert payload["alignment"]["enabled"] is True
    pairs = payload["alignment"]["aligned_pairs"]
    assert len(pairs) == 3
    assert pairs[0]["token_id"] == 10
    assert pairs[0]["value_deltas"] == {"activation": pytest.approx(0.5)}
    assert pairs[1]["left_index"] is None  # inserted token 99
    assert pairs[1]["token_id"] == 99

    # 2. Missing run returns 404
    status, _ = _get(
        server,
        "/api/v1/comparisons/prompt?left_run=missing&left_sample=sample-0&right_run=fixture-run&right_sample=sample-1",
    )
    assert status == 404

    # 3. Missing query params returns 400
    status, _ = _get(
        server,
        "/api/v1/comparisons/prompt?left_run=fixture-run",
    )
    assert status == 400

