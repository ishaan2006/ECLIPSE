"""F11 numeric agreement: the read-only API must return exactly what the saved database holds.

The fixture is collected through the real CLI. The truth values come from an independent sqlite3/json read
(tests/ffn_f11_support.py), not from the server. Negative cases prove the comparison fails on a perturbed number,
on a corrupted copy of the database, and on a null that became a real zero.
"""

from __future__ import annotations

import json
import shutil
import sqlite3
import threading
from http.client import HTTPConnection
from pathlib import Path
from urllib.parse import quote

import pytest

import tools.ffn_observatory.server.app as observatory_app
from tests.ffn_f11_support import (
    ANCHOR_BANK_IDENTIFIER,
    DATABASE_FILE,
    OBSERVED_BANK_IDENTIFIER,
    UNOBSERVED_BANK_IDENTIFIER,
    assert_api_bank_agrees_with_truth,
    build_stage3_fixture_run,
    compare_api_bank_to_truth,
    read_truth_from_database,
)
from tools.ffn_observatory.server import create_server


def _get_json(port: int, route: str) -> tuple[int, dict]:
    connection = HTTPConnection("127.0.0.1", port, timeout=5)
    try:
        connection.request("GET", route)
        response = connection.getresponse()
        return response.status, json.loads(response.read())
    finally:
        connection.close()


@pytest.fixture
def served_fixture(tmp_path: Path):
    """Serve the CLI-collected fixture with the same in-process server the F08 tests use."""
    runs_root = tmp_path / "runs"
    run_directory = build_stage3_fixture_run(runs_root)
    server = create_server(runs_root, port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server.server_port, run_directory
    finally:
        server.shutdown()
        thread.join(timeout=5)
        server.server_close()


def _api_bank(port: int, run_id: str, bank_identifier: str) -> dict:
    status, payload = _get_json(port, f"/api/runs/{quote(run_id, safe='')}/banks/{quote(bank_identifier, safe='')}")
    assert status == 200, payload
    return payload


def test_every_bank_and_neuron_from_api_matches_the_database(served_fixture) -> None:
    port, run_directory = served_fixture
    truth = read_truth_from_database(run_directory)
    assert truth["status"] == "completed"
    assert truth["result_label"] == "[host]"
    status, details = _get_json(port, f"/api/runs/{truth['run_id']}")
    assert status == 200
    assert {bank["bank_identifier"] for bank in details["banks"]} == set(truth["banks"])
    for bank_identifier, truth_bank in truth["banks"].items():
        assert_api_bank_agrees_with_truth(_api_bank(port, truth["run_id"], bank_identifier), truth_bank)


def test_fixture_contains_observed_unobserved_and_anchor_banks(served_fixture) -> None:
    _, run_directory = served_fixture
    truth = read_truth_from_database(run_directory)
    # Hand check: top-1 routing over four experts leaves routed:2 with zero opportunities, while the anchor sees all rows.
    assert truth["banks"][UNOBSERVED_BANK_IDENTIFIER]["bank_opportunities"] == 0
    assert truth["banks"][OBSERVED_BANK_IDENTIFIER]["bank_opportunities"] > 0
    assert truth["banks"][ANCHOR_BANK_IDENTIFIER]["bank_opportunities"] == truth["layer_opportunities"][0]
    assert sum(bank["bank_opportunities"] for name, bank in truth["banks"].items()
               if name.startswith("layer:0/routed:")) == truth["layer_opportunities"][0]


def test_unobserved_bank_keeps_null_for_rates_and_moments_not_zero(served_fixture) -> None:
    port, run_directory = served_fixture
    truth = read_truth_from_database(run_directory)
    api_bank = _api_bank(port, truth["run_id"], UNOBSERVED_BANK_IDENTIFIER)
    for neuron in api_bank["neurons"]:
        assert neuron["conditional_rate"] is None  # zero opportunities: a rate does not exist
        assert neuron["global_rate"] == 0.0  # the layer had opportunities in other banks, so 0 over a real denominator
        assert neuron["finite_count"] == "0"
        assert neuron["mean"] is None and neuron["minimum"] is None and neuron["maximum"] is None
    assert compare_api_bank_to_truth(api_bank, truth["banks"][UNOBSERVED_BANK_IDENTIFIER]) == []


def test_real_zero_moment_is_zero_not_null(served_fixture) -> None:
    port, run_directory = served_fixture
    truth = read_truth_from_database(run_directory)
    observed = truth["banks"][OBSERVED_BANK_IDENTIFIER]["neurons"]
    # Neuron 1 of the observed bank has ten finite observations, all exactly zero: mean and maximum are real 0.0.
    assert observed[1]["finite_count"] == 10 and observed[1]["maximum"] == 0.0
    neuron_one = next(n for n in _api_bank(port, truth["run_id"], OBSERVED_BANK_IDENTIFIER)["neurons"] if n["neuron_index"] == 1)
    assert neuron_one["maximum"] == 0.0 and neuron_one["maximum"] is not None
    assert neuron_one["mean"] == 0.0


def test_negative_perturbed_api_count_is_detected(served_fixture, monkeypatch) -> None:
    port, run_directory = served_fixture
    truth = read_truth_from_database(run_directory)
    original_bank_details = observatory_app._bank_details

    def perturbed_bank_details(run_path, bank_identifier):
        payload = original_bank_details(run_path, bank_identifier)
        if payload is not None and bank_identifier == OBSERVED_BANK_IDENTIFIER:
            payload["neurons"][2]["activation_count"] = str(int(payload["neurons"][2]["activation_count"]) + 1)
        return payload

    monkeypatch.setattr(observatory_app, "_bank_details", perturbed_bank_details)
    api_bank = _api_bank(port, truth["run_id"], OBSERVED_BANK_IDENTIFIER)
    problems = compare_api_bank_to_truth(api_bank, truth["banks"][OBSERVED_BANK_IDENTIFIER])
    assert any("neuron 2 activation_count" in problem for problem in problems)
    with pytest.raises(AssertionError, match="API disagrees with database"):
        assert_api_bank_agrees_with_truth(api_bank, truth["banks"][OBSERVED_BANK_IDENTIFIER])


def test_negative_corrupted_database_copy_is_detected(tmp_path: Path) -> None:
    original = build_stage3_fixture_run(tmp_path / "original")
    truth = read_truth_from_database(original)
    copied_root = tmp_path / "corrupted" / "runs"
    copied_run = copied_root / original.name
    shutil.copytree(original, copied_run)
    connection = sqlite3.connect(copied_run / DATABASE_FILE)
    with connection:
        connection.execute(
            "UPDATE neuron_stats SET activation_count = activation_count + 1 WHERE bank_identifier = ? AND neuron_index = 0",
            (OBSERVED_BANK_IDENTIFIER,),
        )
    connection.close()
    server = create_server(copied_root, port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        api_bank = _api_bank(server.server_port, truth["run_id"], OBSERVED_BANK_IDENTIFIER)
        problems = compare_api_bank_to_truth(api_bank, truth["banks"][OBSERVED_BANK_IDENTIFIER])
        assert problems and "neuron 0 activation_count" in problems[0]
    finally:
        server.shutdown()
        thread.join(timeout=5)
        server.server_close()


def test_negative_null_turned_into_zero_is_detected(served_fixture, monkeypatch) -> None:
    port, run_directory = served_fixture
    truth = read_truth_from_database(run_directory)
    original_bank_details = observatory_app._bank_details

    def zero_for_null(run_path, bank_identifier):
        payload = original_bank_details(run_path, bank_identifier)
        if payload is not None and bank_identifier == UNOBSERVED_BANK_IDENTIFIER:
            for neuron in payload["neurons"]:
                if neuron["mean"] is None:
                    neuron["mean"] = 0.0
        return payload

    monkeypatch.setattr(observatory_app, "_bank_details", zero_for_null)
    api_bank = _api_bank(port, truth["run_id"], UNOBSERVED_BANK_IDENTIFIER)
    assert any("mean" in problem for problem in compare_api_bank_to_truth(api_bank, truth["banks"][UNOBSERVED_BANK_IDENTIFIER]))
