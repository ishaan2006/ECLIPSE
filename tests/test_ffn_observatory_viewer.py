"""Static viewer assets are served alongside the F08 run API."""
from __future__ import annotations

import csv
import io
import json
import threading
from http.client import HTTPConnection
from pathlib import Path

import pytest

from tests.test_ffn_observatory_server import _make_run
from tools.ffn_observatory.server import create_server


def _raw(server, route: str) -> tuple[int, dict[str, str], str]:
    connection = HTTPConnection("127.0.0.1", server.server_port, timeout=3)
    connection.request("GET", route)
    response = connection.getresponse()
    result = response.status, dict(response.getheaders()), response.read().decode()
    connection.close()
    return result


def test_viewer_assets_are_served_by_observatory_server(tmp_path: Path) -> None:
    root = tmp_path / "runs"
    root.mkdir()
    server = create_server(root, port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        for route, content_type, marker in (
            ("/", "text/html", "2D activation heatmap"),
            ("/viewer.js", "text/javascript", "WebGL unavailable"),
            ("/viewer.css", "text/css", "--acid"),
        ):
            connection = HTTPConnection("127.0.0.1", server.server_port, timeout=3)
            connection.request("GET", route)
            response = connection.getresponse()
            body = response.read().decode()
            connection.close()
            assert response.status == 200
            assert content_type in response.getheader("Content-Type", "")
            assert marker in body
    finally:
        server.shutdown()
        thread.join(timeout=2)
        server.server_close()


def test_viewer_has_accessible_heatmap_table_sort_and_export_controls(tmp_path: Path) -> None:
    root = tmp_path / "runs"
    root.mkdir()
    server = create_server(root, port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        connection = HTTPConnection("127.0.0.1", server.server_port, timeout=3)
        connection.request("GET", "/")
        response = connection.getresponse()
        html = response.read().decode()
        connection.close()
        assert response.status == 200
        for marker in ('id="heatmap"', 'id="sort-select"', 'scope="col"', 'Download neuron CSV', 'Download bank JSON', 'aria-label="Viewer controls"'):
            assert marker in html
    finally:
        server.shutdown()
        thread.join(timeout=2)
        server.server_close()


def test_neuron_and_bank_exports_are_downloadable_csv_and_json(tmp_path: Path) -> None:
    run_dir = _make_run(tmp_path / "runs")
    server = create_server(run_dir.parent, port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        status, headers, body = _raw(server, "/api/runs/fixture-run/export/neurons.csv")
        assert status == 200 and "text/csv" in headers["Content-Type"]
        assert headers["Content-Disposition"] == 'attachment; filename="neurons.csv"'
        rows = list(csv.DictReader(io.StringIO(body)))
        assert len(rows) == 2
        assert rows[0]["bank_identifier"] == "layer:0/routed:0"
        assert rows[0]["activation_count"] == "2"
        assert rows[0]["conditional_rate"] == str(2 / 3)

        status, headers, body = _raw(server, "/api/runs/fixture-run/export/neurons.json")
        assert status == 200 and "application/json" in headers["Content-Type"]
        neurons = json.loads(body)
        assert neurons[1]["activation_count"] == "1"
        assert neurons[1]["mean"] == pytest.approx(1.0)

        status, _, body = _raw(server, "/api/runs/fixture-run/export/banks.csv")
        assert status == 200
        banks = list(csv.DictReader(io.StringIO(body)))
        assert banks == [{"bank_identifier": "layer:0/routed:0", "layer_index": "0", "bank_kind": "routed", "expert_index": "0", "neuron_count": "2", "bank_opportunities": "3", "layer_opportunities": "3"}]
        assert _raw(server, "/api/runs/fixture-run/export/banks.json")[0] == 200
        assert _raw(server, "/api/runs/fixture-run/export/nope.csv")[0] == 404
    finally:
        server.shutdown()
        thread.join(timeout=2)
        server.server_close()
