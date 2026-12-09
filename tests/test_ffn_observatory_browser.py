"""F11 real-browser tests for the FFN Observatory viewer (Playwright + Chromium, marker ``browser``).

Each test starts the real ``python -m tools.ffn_observatory serve`` process on a free port, opens the viewer in
headless Chromium, and checks what is rendered. Expected values come from the saved database through an independent
sqlite3/json read (tests/ffn_f11_support.py), and from the API JSON. Screenshots are written under
build/ffn_observatory/screenshots/.

Run with: make -C tests browser   (requires: .venv/bin/python -m playwright install chromium)
"""

from __future__ import annotations

import csv
import io
import json
import os
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from urllib.parse import quote

import pytest

pytestmark = pytest.mark.browser
sync_api = pytest.importorskip("playwright.sync_api")

from tests.ffn_f11_support import (
    ANCHOR_BANK_IDENTIFIER,
    OBSERVED_BANK_IDENTIFIER,
    UNOBSERVED_BANK_IDENTIFIER,
    build_stage3_fixture_run,
    compare_api_bank_to_truth,
    read_truth_from_database,
)

REPOSITORY_ROOT = Path(__file__).resolve().parent.parent
SCREENSHOT_DIRECTORY = REPOSITORY_ROOT / "build" / "ffn_observatory" / "screenshots"
UNOBSERVED_GRAY_RGB = (98, 106, 103)  # viewer.js UNOBSERVED_GRAY = #626a67
CDN_PATTERN = "https://cdn.jsdelivr.net/**"
MOMENT_COLUMNS = (4, 5, 6)  # minimum, maximum, mean in the table


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def _start_serve(runs_root: Path) -> tuple[subprocess.Popen, str]:
    port = _free_port()
    environment = {**os.environ, "PYTHONPATH": str(REPOSITORY_ROOT)}
    process = subprocess.Popen(
        [sys.executable, "-m", "tools.ffn_observatory", "serve", "--run", str(runs_root), "--port", str(port)],
        cwd=REPOSITORY_ROOT, env=environment, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
    )
    base_url = f"http://127.0.0.1:{port}"
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"serve exited early: {process.stderr.read().decode(errors='replace')}")
        try:
            with urllib.request.urlopen(base_url + "/api/health", timeout=1) as response:
                if response.status == 200:
                    return process, base_url
        except OSError:
            time.sleep(0.1)
    process.kill()
    raise RuntimeError("serve did not answer /api/health within 30 seconds")


def _stop_serve(process: subprocess.Popen) -> None:
    if process.poll() is None:
        process.terminate()
        process.wait(timeout=15)
    process.stderr.close()


def _get_json(base_url: str, route: str):
    with urllib.request.urlopen(base_url + route, timeout=10) as response:
        return json.loads(response.read())


@pytest.fixture(scope="module")
def browser():
    with sync_api.sync_playwright() as playwright:
        try:
            chromium = playwright.chromium.launch(headless=True)
        except Exception as error:  # noqa: BLE001 - surfaced as a clear failure, never a silent skip
            pytest.fail(f"Chromium is not installed for Playwright ({error}). "
                        "Run: .venv/bin/python -m playwright install chromium")
        yield chromium
        chromium.close()


@pytest.fixture(scope="module")
def fixture_run(tmp_path_factory):
    root = tmp_path_factory.mktemp("f11-browser-fixture")
    runs_root = root / "runs"
    run_directory = build_stage3_fixture_run(runs_root)
    return runs_root, run_directory, read_truth_from_database(run_directory)


@pytest.fixture(scope="module")
def served(fixture_run):
    runs_root, _, truth = fixture_run
    process, base_url = _start_serve(runs_root)
    try:
        yield base_url, truth
    finally:
        _stop_serve(process)


def _open_page(browser, *, viewport=(1280, 900), block_cdn=False):
    context = browser.new_context(viewport={"width": viewport[0], "height": viewport[1]}, device_scale_factor=1)
    if block_cdn:
        context.route(CDN_PATTERN, lambda route: route.abort())
    page = context.new_page()
    page.errors = []
    page.on("pageerror", lambda error: page.errors.append(str(error)))
    return context, page


def _load_viewer(page, base_url: str) -> None:
    page.goto(base_url + "/", wait_until="domcontentloaded")
    page.wait_for_function("() => document.getElementById('run-status').textContent.includes('available')", timeout=20000)
    page.wait_for_function("() => document.querySelectorAll('#neuron-rows tr').length > 0", timeout=20000)
    # The 3D decision is final once three.js either loaded (ready) or failed (fallback). Wait for it, never race it.
    page.wait_for_function("() => document.body.dataset.threeState !== 'loading'", timeout=30000)


def _select_bank(page, bank_identifier: str) -> None:
    page.select_option("#bank-select", bank_identifier)
    page.wait_for_function("(id) => document.getElementById('bank-title').textContent === id", arg=bank_identifier,
                           timeout=20000)


def _table_rows(page) -> list[list[str]]:
    return page.evaluate("""() => Array.from(document.querySelectorAll('#neuron-rows tr'))
        .map(row => Array.from(row.children).map(cell => cell.textContent))""")


def _rate_text(value):
    return "unobserved" if value is None else f"{value * 100:.4f}%"


def _check_table_against_neurons(rows: list[list[str]], neurons: list[dict], *, unobserved: bool) -> None:
    """Every table cell must equal the value in the given neuron records (API JSON or database truth)."""
    by_index = {neuron["neuron_index"]: neuron for neuron in neurons}
    assert len(rows) == len(neurons)
    for row in rows:
        neuron = by_index[int(row[0])]
        assert row[1] == ("unobserved" if unobserved else str(neuron["activation_count"])), row
        assert row[2] == ("unobserved" if unobserved else _rate_text(neuron["conditional_rate"])), row
        assert row[3] == ("unobserved" if unobserved else _rate_text(neuron["global_rate"])), row
        for column, name in zip(MOMENT_COLUMNS, ("minimum", "maximum", "mean"), strict=True):
            if unobserved:
                assert row[column] == "unobserved", row
            elif neuron[name] is None:
                assert row[column] == "unavailable", f"null {name} must render as unavailable, not {row[column]!r}"
            else:
                assert float(row[column]) == pytest.approx(neuron[name], rel=1e-9, abs=1e-12), (name, row)
        if unobserved:
            assert row[7] == "unobserved", row
        elif neuron["saturation_count"] is None:
            assert row[7] == "unavailable", row
        else:
            assert row[7] == str(neuron["saturation_count"]), row


def _truth_neurons(truth_bank: dict) -> list[dict]:
    return [{"neuron_index": index, **values} for index, values in sorted(truth_bank["neurons"].items())]


def _api_neurons(api_bank: dict) -> list[dict]:
    return api_bank["neurons"]


def _heatmap_pixel(page, index: int) -> tuple[int, int, int]:
    return tuple(page.evaluate("""(index) => {
        const canvas = document.getElementById('heatmap');
        const columns = Math.max(1, Math.floor(Math.max(600, canvas.clientWidth) / 24));
        const x = (index % columns) * 24 + 3;
        const y = Math.floor(index / columns) * 24 + 3;
        return Array.from(canvas.getContext('2d').getImageData(x, y, 1, 1).data.slice(0, 3));
    }""", index))


def _save_screenshot(page, name: str) -> Path:
    SCREENSHOT_DIRECTORY.mkdir(parents=True, exist_ok=True)
    path = SCREENSHOT_DIRECTORY / name
    page.screenshot(path=str(path), full_page=True)
    return path


def test_run_list_and_bank_choices_load_from_the_api(browser, served) -> None:
    base_url, truth = served
    context, page = _open_page(browser)
    try:
        _load_viewer(page, base_url)
        assert page.locator("#run-select option").all_text_contents() == [f"{truth['run_id']} · [host]"]
        assert page.input_value("#run-select") == truth["run_id"]
        assert page.text_content("#run-status") == "1 run available"
        bank_options = page.locator("#bank-select option").evaluate_all("(options) => options.map(o => o.value)")
        assert sorted(bank_options) == sorted(name for name, bank in truth["banks"].items() if bank["layer_index"] == 0)
        assert page.errors == []
    finally:
        context.close()


def test_selected_bank_renders_table_heatmap_and_3d_or_documented_fallback(browser, served) -> None:
    base_url, truth = served
    context, page = _open_page(browser)
    try:
        _load_viewer(page, base_url)
        _select_bank(page, OBSERVED_BANK_IDENTIFIER)
        truth_bank = truth["banks"][OBSERVED_BANK_IDENTIFIER]
        assert len(_table_rows(page)) == truth_bank["neuron_count"]
        assert page.text_content("#heatmap-max") == str(max(n["activation_count"] for n in truth_bank["neurons"].values()))
        assert page.evaluate("() => document.getElementById('heatmap').width") > 0
        state = page.evaluate("""() => ({
            three_state: document.body.dataset.threeState,
            canvas_hidden: document.getElementById('scene').hidden,
            note_hidden: document.getElementById('webgl-note').hidden,
            note: document.getElementById('webgl-note').textContent,
            has_webgl_context: !!document.getElementById('scene').getContext('webgl2'),
        })""")
        assert state["three_state"] in ("ready", "fallback")
        if state["canvas_hidden"]:
            # Documented fallback: the note explains why 3D is off and the 2D views carry the data.
            assert not state["note_hidden"] and "WebGL unavailable" in state["note"]
            mode = "fallback-2d"
        else:
            assert state["note_hidden"] and state["has_webgl_context"]
            mode = "webgl-3d"
        print(f"3D view mode in this run: {mode}")
        assert page.errors == []
        _save_screenshot(page, "desktop_observed_bank.png")
    finally:
        context.close()


def test_table_numbers_match_api_json_and_sqlite_for_every_neuron(browser, served) -> None:
    base_url, truth = served
    context, page = _open_page(browser)
    try:
        _load_viewer(page, base_url)
        checked_neurons = 0
        for bank_identifier in (OBSERVED_BANK_IDENTIFIER, ANCHOR_BANK_IDENTIFIER):
            _select_bank(page, bank_identifier)
            api_bank = _get_json(base_url, f"/api/runs/{quote(truth['run_id'], safe='')}/banks/{quote(bank_identifier, safe='')}")
            # The API itself must agree with the independent database read before the table is judged.
            assert compare_api_bank_to_truth(api_bank, truth["banks"][bank_identifier]) == []
            rows = _table_rows(page)
            assert len(rows) == api_bank["neuron_count"]
            checked_neurons += len(rows)
            _check_table_against_neurons(rows, _api_neurons(api_bank), unobserved=False)
            _check_table_against_neurons(rows, _truth_neurons(truth["banks"][bank_identifier]), unobserved=False)
        assert checked_neurons >= 3
    finally:
        context.close()


def test_unobserved_bank_shows_unobserved_not_zero_and_gray_heatmap(browser, served) -> None:
    base_url, truth = served
    context, page = _open_page(browser)
    try:
        _load_viewer(page, base_url)
        _select_bank(page, UNOBSERVED_BANK_IDENTIFIER)
        assert "Bank unobserved" in page.text_content("#summary")
        rows = _table_rows(page)
        truth_bank = truth["banks"][UNOBSERVED_BANK_IDENTIFIER]
        assert len(rows) == truth_bank["neuron_count"]
        for row in rows:
            assert row[1] == "unobserved" and row[2] == "unobserved" and row[4:7] == ["unobserved"] * 3
            assert "0" not in row[1:3]
        for index in range(truth_bank["neuron_count"]):
            assert _heatmap_pixel(page, index) == UNOBSERVED_GRAY_RGB, f"neuron {index} is not drawn as unobserved"
        assert page.errors == []
        _save_screenshot(page, "desktop_unobserved_bank.png")
    finally:
        context.close()


def test_real_zero_is_shown_as_zero_and_heatmap_colors_observed_neurons(browser, served) -> None:
    base_url, _truth = served
    context, page = _open_page(browser)
    try:
        _load_viewer(page, base_url)
        _select_bank(page, OBSERVED_BANK_IDENTIFIER)
        rows = _table_rows(page)
        neuron_one = next(row for row in rows if row[0] == "1")
        # Ten finite observations, all exactly zero: a real 0, never "unavailable".
        assert neuron_one[5] == "0" and neuron_one[6] == "0"
        assert _heatmap_pixel(page, 1) != UNOBSERVED_GRAY_RGB
    finally:
        context.close()


def test_sorting_and_filter_match_database_counts(browser, served) -> None:
    base_url, truth = served
    context, page = _open_page(browser)
    try:
        _load_viewer(page, base_url)
        _select_bank(page, OBSERVED_BANK_IDENTIFIER)
        truth_bank = truth["banks"][OBSERVED_BANK_IDENTIFIER]
        page.select_option("#sort-select", "activation_count")
        counts = [int(row[1]) for row in _table_rows(page)]
        assert counts == sorted((n["activation_count"] for n in truth_bank["neurons"].values()), reverse=True)
        page.select_option("#neuron-filter", "activated")
        activated = [row for row in _table_rows(page)]
        expected_activated = [i for i, n in truth_bank["neurons"].items() if n["activation_count"] > 0]
        assert sorted(int(row[0]) for row in activated) == sorted(expected_activated)
        assert page.text_content("#table-status").startswith(f"{len(expected_activated)} of {truth_bank['neuron_count']}")
        page.select_option("#neuron-filter", "not-activated")
        inactive = [int(row[0]) for row in _table_rows(page)]
        assert sorted(inactive) == sorted(i for i, n in truth_bank["neurons"].items() if n["activation_count"] == 0)
    finally:
        context.close()


def test_empty_filter_state_on_unobserved_bank_is_explained_not_blank(browser, served) -> None:
    base_url, _truth = served
    context, page = _open_page(browser)
    try:
        _load_viewer(page, base_url)
        _select_bank(page, UNOBSERVED_BANK_IDENTIFIER)
        page.select_option("#neuron-filter", "activated")
        rows = _table_rows(page)
        assert len(rows) == 1 and "Bank unobserved" in rows[0][0]
        assert page.get_attribute("#neuron-rows td", "class") == "empty-row"
        _save_screenshot(page, "desktop_empty_filter_state.png")
    finally:
        context.close()


def test_keyboard_selects_a_row_and_fills_details(browser, served) -> None:
    base_url, truth = served
    context, page = _open_page(browser)
    try:
        _load_viewer(page, base_url)
        _select_bank(page, OBSERVED_BANK_IDENTIFIER)
        page.focus("#neuron-rows tr")
        page.keyboard.press("Enter")
        details = page.text_content("#details")
        assert "Neuron 0" in details and f"Activation count: {truth['banks'][OBSERVED_BANK_IDENTIFIER]['neurons'][0]['activation_count']}" in details
        assert page.locator("#neuron-rows tr.selected").count() == 1
    finally:
        context.close()


def test_exports_are_linked_and_serve_the_same_neuron_count(browser, served) -> None:
    base_url, truth = served
    context, page = _open_page(browser)
    try:
        _load_viewer(page, base_url)
        href = page.get_attribute("#neurons-csv", "href")
        assert href == f"/api/runs/{quote(truth['run_id'], safe='')}/export/neurons.csv"
        with urllib.request.urlopen(base_url + href, timeout=10) as response:
            lines = response.read().decode().strip().splitlines()
        expected_rows = sum(bank["neuron_count"] for bank in truth["banks"].values())
        assert len(lines) - 1 == expected_rows
    finally:
        context.close()


def test_f09_hover_count_equals_sqlite_database(browser, served) -> None:
    """F09 gate: hovering a neuron displays activation count matching SQLite truth."""
    base_url, truth = served
    context, page = _open_page(browser)
    try:
        _load_viewer(page, base_url)
        _select_bank(page, OBSERVED_BANK_IDENTIFIER)
        page.wait_for_function("() => document.body.dataset.threeState === 'ready'", timeout=15000)

        # Retrieve exact screen coordinate of bar 0
        coords = page.evaluate("""() => {
            const canvas = document.getElementById('scene');
            const rect = canvas.getBoundingClientRect();
            return {
                clientX: rect.left + rect.width / 2,
                clientY: rect.top + rect.height / 2
            };
        }""")

        # Move mouse over the 3D canvas center to trigger onHover
        page.mouse.move(coords["clientX"], coords["clientY"])
        page.wait_for_function("() => !document.getElementById('tooltip').hidden", timeout=10000)

        tooltip_text = page.text_content("#tooltip")
        truth_bank = truth["banks"][OBSERVED_BANK_IDENTIFIER]
        # Tooltip should display neuron index and activation count matching database
        assert "activations " in tooltip_text
        # Picked neuron index from tooltip
        import re
        match = re.search(r"Neuron (\d+) · activations (\d+)", tooltip_text)
        assert match is not None
        neuron_idx = int(match.group(1))
        shown_count = int(match.group(2))
        expected_count = int(truth_bank["neurons"][neuron_idx]["activation_count"])
        assert shown_count == expected_count
    finally:
        context.close()


def test_f09_camera_controls_and_reset(browser, served) -> None:
    """F09 gate: camera controls allow orbit/pan and reset restores default orientation."""
    base_url, _truth = served
    context, page = _open_page(browser)
    try:
        _load_viewer(page, base_url)
        _select_bank(page, OBSERVED_BANK_IDENTIFIER)
        page.wait_for_function("() => document.body.dataset.threeState === 'ready'", timeout=15000)

        # Ensure reset baseline
        page.click("#reset-camera")
        initial_cam = page.evaluate("() => ({ x: window.__observatory.camera.position.x, y: window.__observatory.camera.position.y, z: window.__observatory.camera.position.z })")
        canvas = page.locator("#scene")
        box = canvas.bounding_box()
        assert box is not None

        # Drag to orbit camera
        page.mouse.move(box["x"] + box["width"] / 2, box["y"] + box["height"] / 2)
        page.mouse.down()
        page.mouse.move(box["x"] + box["width"] / 2 + 80, box["y"] + box["height"] / 2 + 60)
        page.mouse.up()

        moved_cam = page.evaluate("() => ({ x: window.__observatory.camera.position.x, y: window.__observatory.camera.position.y, z: window.__observatory.camera.position.z })")
        assert moved_cam != initial_cam, "Camera position must change after mouse drag"

        # Click reset view button
        page.click("#reset-camera")
        reset_cam = page.evaluate("() => ({ x: window.__observatory.camera.position.x, y: window.__observatory.camera.position.y, z: window.__observatory.camera.position.z })")
        assert reset_cam["x"] == pytest.approx(initial_cam["x"], abs=0.5)
        assert reset_cam["y"] == pytest.approx(initial_cam["y"], abs=0.5)
        assert reset_cam["z"] == pytest.approx(initial_cam["z"], abs=0.5)
    finally:
        context.close()


def test_f09_export_agreement_with_sqlite_database(browser, served) -> None:
    """F09 gate: exported CSV and JSON fields agree with SQLite database truth."""
    base_url, truth = served
    context, page = _open_page(browser)
    try:
        _load_viewer(page, base_url)
        csv_href = page.get_attribute("#neurons-csv", "href")
        with urllib.request.urlopen(base_url + csv_href, timeout=10) as response:
            csv_content = response.read().decode("utf-8")
        csv_rows = list(csv.DictReader(io.StringIO(csv_content)))

        json_href = page.get_attribute("#neurons-json", "href")
        with urllib.request.urlopen(base_url + json_href, timeout=10) as response:
            json_rows = json.loads(response.read().decode("utf-8"))

        by_bank_csv = {}
        for r in csv_rows:
            by_bank_csv.setdefault(r["bank_identifier"], {})[int(r["neuron_index"])] = r

        by_bank_json = {}
        for r in json_rows:
            by_bank_json.setdefault(r["bank_identifier"], {})[int(r["neuron_index"])] = r

        for bank_id, truth_bank in truth["banks"].items():
            for n_idx, truth_neuron in truth_bank["neurons"].items():
                csv_entry = by_bank_csv[bank_id][n_idx]
                json_entry = by_bank_json[bank_id][n_idx]

                # Activation count exact agreement
                expected_act = str(truth_neuron["activation_count"])
                assert csv_entry["activation_count"] == expected_act
                assert json_entry["activation_count"] == expected_act

                # Finite count exact agreement
                expected_finite = str(truth_neuron["finite_count"])
                assert csv_entry["finite_count"] == expected_finite
                assert json_entry["finite_count"] == expected_finite

                # Zero count exact agreement
                expected_zero = str(truth_neuron["zero_count"])
                assert csv_entry["zero_count"] == expected_zero
                assert json_entry["zero_count"] == expected_zero

                # Mean agreement (when observed)
                if truth_neuron["mean"] is not None:
                    assert float(csv_entry["mean"]) == pytest.approx(truth_neuron["mean"], rel=1e-5)
                    assert json_entry["mean"] == pytest.approx(truth_neuron["mean"], rel=1e-5)
    finally:
        context.close()


def test_f09_zero_vs_unobserved_display(browser, served) -> None:
    """F09 gate: real zero activation is shown as 0, whereas unobserved bank is shown as unobserved."""
    base_url, _truth = served
    context, page = _open_page(browser)
    try:
        _load_viewer(page, base_url)

        # 1. Observed bank with a real zero activation neuron
        _select_bank(page, OBSERVED_BANK_IDENTIFIER)
        rows = _table_rows(page)
        zero_row = next(row for row in rows if row[0] == "1")
        assert zero_row[1] == "0"
        assert zero_row[5] == "0"

        # 2. Unobserved bank
        _select_bank(page, UNOBSERVED_BANK_IDENTIFIER)
        unobs_rows = _table_rows(page)
        for r in unobs_rows:
            assert r[1] == "unobserved"
            assert r[2] == "unobserved"
            assert r[1] != "0"
            assert r[2] != "0"

        assert _heatmap_pixel(page, 0) == UNOBSERVED_GRAY_RGB
    finally:
        context.close()


def test_missing_capture_renders_unavailable_not_zero(browser, served) -> None:
    base_url, truth = served
    context, page = _open_page(browser)
    try:
        def drop_saturation_for_neuron_zero(route):
            response = route.fetch()
            payload = response.json()
            for neuron in payload["neurons"]:
                if neuron["neuron_index"] == 0:
                    neuron["saturation_count"] = None  # counter not captured for this bank
            route.fulfill(response=response, json=payload)

        page.route(f"{base_url}/api/runs/*/banks/{quote(OBSERVED_BANK_IDENTIFIER, safe='')}",
                   drop_saturation_for_neuron_zero)
        _load_viewer(page, base_url)
        _select_bank(page, OBSERVED_BANK_IDENTIFIER)
        rows = _table_rows(page)
        assert rows[0][7] == "unavailable"
        assert rows[1][7] == str(truth["banks"][OBSERVED_BANK_IDENTIFIER]["neurons"][1]["saturation_count"])
    finally:
        context.close()


def test_unsupported_view_fallback_keeps_2d_inspection_working_without_cdn(browser, served) -> None:
    base_url, truth = served
    context, page = _open_page(browser, block_cdn=True)
    try:
        _load_viewer(page, base_url)
        _select_bank(page, OBSERVED_BANK_IDENTIFIER)
        assert page.is_hidden("#scene")
        assert "WebGL unavailable" in page.text_content("#webgl-note")
        assert page.is_disabled("#reset-camera")
        truth_bank = truth["banks"][OBSERVED_BANK_IDENTIFIER]
        _check_table_against_neurons(_table_rows(page), _truth_neurons(truth_bank), unobserved=False)
        assert page.errors == []
        _save_screenshot(page, "fallback_2d_without_webgl.png")
    finally:
        context.close()


def test_error_state_after_server_stops_clears_stale_numbers(browser, fixture_run) -> None:
    runs_root, _, _truth = fixture_run
    process, base_url = _start_serve(runs_root)
    context, page = _open_page(browser)
    try:
        _load_viewer(page, base_url)
        _select_bank(page, OBSERVED_BANK_IDENTIFIER)
        assert len(_table_rows(page)) > 0
        _stop_serve(process)
        page.select_option("#bank-select", "layer:0/routed:1")
        page.wait_for_function("() => document.getElementById('run-status').textContent === 'Data unavailable'", timeout=20000)
        assert page.text_content("#summary").startswith("Unable to load bank:")
        assert page.text_content("#bank-title") == "Bank unavailable"
        assert _table_rows(page) == []
        assert page.text_content("#table-caption") == "No bank loaded"
        _save_screenshot(page, "error_state_server_stopped.png")
    finally:
        context.close()
        if process.poll() is None:
            _stop_serve(process)


def test_phone_width_has_no_horizontal_page_scroll(browser, served) -> None:
    base_url, _truth = served
    context, page = _open_page(browser, viewport=(390, 844))
    try:
        _load_viewer(page, base_url)
        _select_bank(page, OBSERVED_BANK_IDENTIFIER)
        overflow = page.evaluate("() => document.documentElement.scrollWidth - document.documentElement.clientWidth")
        assert overflow <= 0, f"page is {overflow}px wider than the phone viewport"
        _save_screenshot(page, "phone_width_observed_bank.png")
    finally:
        context.close()


@pytest.mark.skipif(not os.environ.get("FFN_F11_REAL_RUN"),
                    reason="set FFN_F11_REAL_RUN=<run directory> to check and screenshot the real checkpoint run")
def test_real_checkpoint_run_table_matches_database_and_screenshots(browser) -> None:
    real_run = Path(os.environ["FFN_F11_REAL_RUN"]).resolve()
    truth = read_truth_from_database(real_run)
    process, base_url = _start_serve(real_run.parent)
    context, page = _open_page(browser)
    try:
        _load_viewer(page, base_url)
        bank_identifier = next(name for name, bank in truth["banks"].items()
                               if bank["bank_opportunities"] > 0 and bank["bank_kind"] == "routed")
        _select_bank(page, bank_identifier)
        api_bank = _get_json(base_url, f"/api/runs/{quote(truth['run_id'], safe='')}/banks/{quote(bank_identifier, safe='')}")
        assert compare_api_bank_to_truth(api_bank, truth["banks"][bank_identifier]) == []
        _check_table_against_neurons(_table_rows(page), _truth_neurons(truth["banks"][bank_identifier]), unobserved=False)
        assert page.errors == []
        _save_screenshot(page, "real_checkpoint_observed_bank.png")
    finally:
        context.close()
        _stop_serve(process)
