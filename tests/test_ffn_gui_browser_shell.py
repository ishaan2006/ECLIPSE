"""Browser tests for the FFN GUI shell (lane B): navigation, router, forms, job console, confirmations, theme, keyboard.

The shell is tested against a fake observatory API served by this file (FakeObservatoryServer). It serves the real
viewer files from tools/ffn_observatory/viewer and a small, deterministic job API that follows
agent_state/ffn_gui/INTERFACES.md section 2 (token header, error envelope, SSE, polling routes). That keeps the shell
testable before the backend lane's routes land. One test at the end uses the real server (create_server) and is
skipped with a reason until FFN_GUI_REAL_SERVER_SHELL=1 is set after the backend lane merges.

Run with: .venv/bin/pytest -q -m browser tests/test_ffn_gui_browser_shell.py   (needs Chromium for Playwright)
"""

from __future__ import annotations

import json
import os
import re
import secrets
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import pytest

pytestmark = pytest.mark.browser
sync_api = pytest.importorskip("playwright.sync_api")

REPOSITORY_ROOT = Path(__file__).resolve().parent.parent
VIEWER_ROOT = REPOSITORY_ROOT / "tools" / "ffn_observatory" / "viewer"
STATIC_CONTENT_TYPES = {".js": "text/javascript; charset=utf-8", ".css": "text/css; charset=utf-8",
                        ".html": "text/html; charset=utf-8", ".svg": "image/svg+xml", ".json": "application/json"}
ACTIVE_RUN_PATH = "/repo/build/fixture-run"


def _parameter(name: str, label: str, kind: str, *, required: bool = False, advanced: bool = False,
               cli_flag: str | None = None, help_text: str = "", default=None) -> dict:
    return {"name": name, "label": label, "kind": kind, "cli_flag": cli_flag or f"--{name}", "required": required,
            "default": default, "help_text": help_text, "advanced": advanced, "choices": [], "minimum": None,
            "maximum": None, "repeatable": False, "allowed_extensions": [], "subcommand_scope": ""}


def _action(action_id: str, title: str, *, side_effect_class: str = "read_only", requires_confirmation: bool = False,
            confirmation_text: str | None = None, parameters: list[dict] | None = None, renderer: str = "table") -> dict:
    return {"action_id": action_id, "title": title, "category": "runs", "group": "Shell tests", "description": f"{title} for tests.",
            "side_effect_class": side_effect_class, "runtime_class": "seconds", "requires_confirmation": requires_confirmation,
            "confirmation_text": confirmation_text, "guard_ids": ["R52"] if action_id == "demo.instant_table" else [],
            "satisfies_capability_ids": ["cli:demo"], "parameters": parameters or [],
            "result": {"renderer": renderer, "parser": "json_stdout", "result_file_parameter_name": None,
                       "run_directory_parameter_name": None, "download_parameter_names": []}}


ACTION_FIXTURES = [
    _action("demo.instant_table", "Instant table", parameters=[
        _parameter("label", "Label", "text", required=True, help_text="Free text shown in the result."),
        _parameter("epsilon", "Epsilon", "number", advanced=True, help_text="A decimal number."),
    ]),
    _action("demo.destructive", "Delete demo files", side_effect_class="destructive", requires_confirmation=True,
            confirmation_text="Deletes build/demo/ and everything inside it."),
    _action("demo.slow_compute", "Slow compute", side_effect_class="long_compute", requires_confirmation=True,
            confirmation_text="Runs about 10 seconds of compute and writes build/slow/."),
]
SLOW_JOB_LINE_COUNT = 200
SLOW_JOB_SECONDS_PER_LINE = 0.05


class FakeObservatoryServer:
    """Serves viewer files and a deterministic job API. Behaviour switches are attributes the tests set."""

    def __init__(self) -> None:
        self.session_token = secrets.token_hex(16)
        self.jobs: dict[str, dict] = {}
        self.events_by_job_id: dict[str, list[tuple[int, str, str]]] = {}
        self.post_bodies_by_path: dict[str, list[dict]] = {}
        self.event_stream_disabled = False
        self.runs_endpoint_failing = False
        self.runs_list: list[dict] = []
        self.shutdown_requests = 0
        self._lock = threading.Lock()
        self._job_sequence = 0
        self._server = ThreadingHTTPServer(("127.0.0.1", 0), self._handler_class())
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self._server.server_port}"

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=2)

    # ---- job model -------------------------------------------------------------------------------------------
    def _append_event(self, job_id: str, event_name: str, data: dict) -> None:
        events = self.events_by_job_id[job_id]
        events.append((len(events) + 1, event_name, json.dumps(data)))

    def _job_record(self, job: dict) -> dict:
        elapsed_seconds = time.time() - job["started_monotonic"] if job["state"] == "running" else job["elapsed_seconds"]
        return {key: value for key, value in job.items() if not key.startswith("_") and key != "started_monotonic"} | {
            "elapsed_seconds": round(elapsed_seconds, 2)}

    def create_job(self, action_id: str, parameters: dict) -> dict:
        with self._lock:
            self._job_sequence += 1
            job_id = f"job-{self._job_sequence:04d}"
            is_slow = action_id == "demo.slow_compute"
            job = {
                "job_id": job_id, "action_id": action_id, "title": next(a["title"] for a in ACTION_FIXTURES if a["action_id"] == action_id),
                "state": "running", "argv_display": [action_id], "parameters": parameters,
                "created_at_utc": "2026-11-13T10:00:00+00:00", "started_at_utc": "2026-11-13T10:00:00+00:00",
                "finished_at_utc": None, "elapsed_seconds": 0.0, "exit_code": None, "last_log_line": "",
                "stdout_line_count": 0, "stderr_line_count": 0, "error_message": None,
                "side_effect_class": "read_only", "result": None, "rerun_of": None,
                "started_monotonic": time.time(), "_cancel_requested": False,
            }
            self.jobs[job_id] = job
            self.events_by_job_id[job_id] = []
            line_count = SLOW_JOB_LINE_COUNT if is_slow else 4
            threading.Thread(target=self._run_job, args=(job_id, line_count, action_id), daemon=True).start()
            return self._job_record(job)

    def _run_job(self, job_id: str, line_count: int, action_id: str) -> None:
        seconds_per_line = SLOW_JOB_SECONDS_PER_LINE if action_id == "demo.slow_compute" else 0.15
        for line_number in range(1, line_count + 1):
            time.sleep(seconds_per_line)
            with self._lock:
                job = self.jobs[job_id]
                if job["_cancel_requested"]:
                    return
                text = f"step {line_number} of {line_count}"
                job["last_log_line"] = text
                job["stdout_line_count"] = line_number
                self._append_event(job_id, "log", {"line_number": line_number, "stream": "stdout", "text": text})
        with self._lock:
            job = self.jobs[job_id]
            job["state"] = "succeeded"
            job["elapsed_seconds"] = round(time.time() - job["started_monotonic"], 2)
            job["exit_code"] = 0
            job["result"] = {"renderer": "table", "parsed": {"columns": ["metric", "value"],
                                                          "rows": [["rows", line_count], ["label", job["parameters"].get("label", "")]]},
                             "artifacts": []}
            self._append_event(job_id, "state", self._job_record(job))

    def cancel_job(self, job_id: str) -> dict | None:
        with self._lock:
            job = self.jobs.get(job_id)
            if job is None:
                return None
            if job["state"] == "running":
                job["_cancel_requested"] = True
                job["state"] = "cancelled"
                job["elapsed_seconds"] = round(time.time() - job["started_monotonic"], 2)
                self._append_event(job_id, "state", self._job_record(job))
            return self._job_record(job)

    # ---- HTTP ----------------------------------------------------------------------------------------------
    def _handler_class(self):
        server = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format, *args):
                return

            def _send_json(self, status: int, payload) -> None:
                body = json.dumps(payload).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def _send_error(self, status: int, message: str, code: str, parameter: str | None = None) -> None:
                self._send_json(status, {"error": message, "parameter": parameter, "code": code})

            def _token_is_valid(self) -> bool:
                return self.headers.get("X-Observatory-Token") == server.session_token

            def _read_json_body(self) -> dict:
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length) if length else b"{}"
                return json.loads(raw or b"{}")

            def _serve_static(self, path: str) -> None:
                if path in ("/", "/index.html"):
                    html = (VIEWER_ROOT / "index.html").read_text(encoding="utf-8")
                    meta = f'<meta name="observatory-session-token" content="{server.session_token}">'
                    body = html.replace('<meta charset="utf-8">', '<meta charset="utf-8">' + meta, 1).encode("utf-8")
                    self._send_bytes(body, "text/html; charset=utf-8")
                    return
                candidate = (VIEWER_ROOT / path.lstrip("/")).resolve()
                if VIEWER_ROOT.resolve() not in candidate.parents or candidate.suffix not in STATIC_CONTENT_TYPES:
                    self._send_error(404, f"No viewer file at {path}.", "not_found")
                    return
                if not candidate.is_file():
                    self._send_error(404, f"No viewer file at {path}.", "not_found")
                    return
                self._send_bytes(candidate.read_bytes(), STATIC_CONTENT_TYPES[candidate.suffix])

            def _send_bytes(self, body: bytes, content_type: str) -> None:
                self.send_response(200)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self) -> None:
                parsed = urlparse(self.path)
                path = parsed.path
                query = parse_qs(parsed.query)
                if not path.startswith("/api/"):
                    self._serve_static(path)
                    return
                if path == "/api/health":
                    self._send_json(200, {"status": "ok", "read_only": True})
                    return
                if path in ("/api/runs", "/api/runs/") or path.startswith("/api/runs/"):
                    pass  # the frozen read-only GET routes (INTERFACES.md section 2) take no token
                elif not self._token_is_valid():
                    self._send_error(403, "The session token is missing or wrong. Reload the page from the URL printed by observatory.sh.", "missing_session_token")
                    return
                if path == "/api/actions":
                    self._send_json(200, {"actions": ACTION_FIXTURES, "categories": ["runs"]})
                elif path == "/api/runs":
                    if server.runs_endpoint_failing:
                        self._send_error(500, "The run list failed on the server. Check the server terminal.", "internal_error")
                        return
                    self._send_json(200, server.runs_list)
                elif path == "/api/server/state":
                    self._send_json(200, {"active_run_path": ACTIVE_RUN_PATH, "repository_root_name": "repo", "port": 0, "pid": 1, "started_at_utc": "2026-11-13T10:00:00+00:00"})
                elif path == "/api/jobs":
                    state_filter = query.get("state", [None])[0]
                    with server._lock:
                        records = [server._job_record(job) for job in server.jobs.values() if state_filter in (None, job["state"])]
                    self._send_json(200, {"jobs": list(reversed(records))})
                elif re.fullmatch(r"/api/jobs/[^/]+", path):
                    job_id = path.rsplit("/", 1)[1]
                    with server._lock:
                        job = server.jobs.get(job_id)
                        record = None if job is None else server._job_record(job)
                    if record is None:
                        self._send_error(404, f"No job {job_id}. It may have been removed; open Jobs to see the current list.", "not_found")
                    else:
                        self._send_json(200, record)
                elif re.fullmatch(r"/api/jobs/[^/]+/log", path):
                    job_id = path.split("/")[3]
                    after_line = int(query.get("after_line", ["0"])[0])
                    with server._lock:
                        lines = [json.loads(data) for _, name, data in server.events_by_job_id.get(job_id, []) if name == "log"]
                    lines = [line for line in lines if line["line_number"] > after_line]
                    self._send_json(200, {"lines": lines, "next_after_line": lines[-1]["line_number"] if lines else after_line})
                elif re.fullmatch(r"/api/jobs/[^/]+/events", path):
                    self._stream_events(path.split("/")[3])
                else:
                    self._send_error(404, f"No API route {path}.", "not_found")

            def _stream_events(self, job_id: str) -> None:
                if server.event_stream_disabled or job_id not in server.events_by_job_id:
                    self._send_error(500, "The event stream is disabled for this test.", "stream_unavailable")
                    return
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.end_headers()
                last_sent_identifier = int(self.headers.get("Last-Event-ID", "0") or 0)
                try:
                    while True:
                        with server._lock:
                            pending = [event for event in server.events_by_job_id[job_id] if event[0] > last_sent_identifier]
                            terminal_sent = any(name == "state" and json.loads(data)["state"] in ("succeeded", "failed", "cancelled", "interrupted")
                                                for _, name, data in pending)
                        for identifier, event_name, data in pending:
                            self.wfile.write(f"id: {identifier}\nevent: {event_name}\ndata: {data}\n\n".encode())
                            last_sent_identifier = identifier
                        self.wfile.flush()
                        if terminal_sent:
                            return
                        time.sleep(0.05)
                except (BrokenPipeError, ConnectionResetError):
                    return  # the browser closed the stream (page reload or unmount); nothing to send any more

            def do_POST(self) -> None:
                path = urlparse(self.path).path
                if self.headers.get("Content-Type", "") != "application/json":
                    self._send_error(415, "POST bodies must be application/json.", "unsupported_media_type")
                    return
                if not self._token_is_valid():
                    self._send_error(403, "The session token is missing or wrong. Reload the page from the URL printed by observatory.sh.", "missing_session_token")
                    return
                body = self._read_json_body()
                server.post_bodies_by_path.setdefault(path, []).append(body)
                if path == "/api/jobs":
                    self._post_job(body)
                elif re.fullmatch(r"/api/jobs/[^/]+/cancel", path):
                    record = server.cancel_job(path.split("/")[3])
                    if record is None:
                        self._send_error(404, "No job with that id.", "not_found")
                    else:
                        self._send_json(200, record)
                elif path == "/api/server/shutdown":
                    server.shutdown_requests += 1
                    self._send_json(200, {"status": "shutting_down"})
                else:
                    self._send_error(404, f"No API route {path}.", "not_found")

            def _post_job(self, body: dict) -> None:
                action = next((a for a in ACTION_FIXTURES if a["action_id"] == body.get("action_id")), None)
                if action is None:
                    self._send_error(404, f"No action {body.get('action_id')!r} in the registry.", "unknown_action")
                    return
                parameters = body.get("parameters", {})
                if action["requires_confirmation"] and not body.get("confirmed"):
                    self._send_json(409, {"error": "This action needs confirmation before it runs.", "parameter": None,
                                          "code": "needs_confirmation", "confirmation_text": action["confirmation_text"]})
                    return
                if action["action_id"] == "demo.instant_table" and not parameters.get("label"):
                    self._send_error(400, "label is required. Type a label, then run again.", "missing_required", "label")
                    return
                self._send_json(201, server.create_job(action["action_id"], parameters))

        return Handler


@pytest.fixture(scope="module")
def browser():
    with sync_api.sync_playwright() as playwright:
        try:
            chromium = playwright.chromium.launch(headless=True)
        except Exception as error:  # noqa: BLE001 - surfaced as a clear failure, never a silent skip
            pytest.fail(f"Chromium is not installed for Playwright ({error}). Run: .venv/bin/python -m playwright install chromium")
        yield chromium
        chromium.close()


@pytest.fixture()
def fake_server():
    server = FakeObservatoryServer()
    server.runs_list = []
    server.start()
    try:
        yield server
    finally:
        server.stop()


def _open(browser, server: FakeObservatoryServer, *, hash_text: str = "", viewport=(1280, 900)):
    context = browser.new_context(viewport={"width": viewport[0], "height": viewport[1]}, device_scale_factor=1)
    page = context.new_page()
    page.errors = []
    page.on("pageerror", lambda error: page.errors.append(str(error)))
    page.goto(server.base_url + "/" + hash_text, wait_until="domcontentloaded")
    return context, page


def _navigate_to_hash(page, hash_text: str) -> None:
    page.evaluate("(hashText) => { window.location.hash = hashText; }", hash_text)


def _inject_component(page, hash_text: str, component_script: str) -> None:
    """Opens a placeholder route (so the page root is free), then runs component code against it in the page."""
    _navigate_to_hash(page, hash_text)
    page_name = hash_text.lstrip("#/").split("/")[0]
    # Wait for the route itself: the previous placeholder's heading is still on screen until the hashchange renders.
    page.wait_for_selector(f"main#page-root[data-page='{page_name}'] .placeholder-page h1")
    page.evaluate("""async () => {
        document.querySelector('#page-root').replaceChildren();
        const host = document.createElement('div');
        host.id = 'test-host';
        document.querySelector('#page-root').append(host);
    }""")
    page.evaluate("async () => { " + component_script + " }")


def _action_panel_script(action_id: str) -> str:
    return (f"const panelModule = await import('/components/action_panel.js');"
            f"window.__unmountPanel = await panelModule.renderActionPanel(document.getElementById('test-host'), '{action_id}');")


def test_shell_renders_navigation_top_bar_and_explore_at_bare_root(browser, fake_server) -> None:
    fake_server.runs_list = []
    context, page = _open(browser, fake_server)
    try:
        page.wait_for_selector("#run-status:has-text('No saved runs')", timeout=15000)
        assert page.locator("#left-nav a[data-route-name]").all_text_contents() == [
            "Home", "Explore", "Runs", "Prompt Lab", "Research", "Experiments", "Jobs", "Setup", "Guide"]
        assert page.get_attribute("#left-nav a[data-route-name='explore']", "aria-current") == "page"
        assert page.text_content("#active-run-chip") == "Run: fixture-run"
        assert page.get_attribute("#active-run-chip", "title") == ACTIVE_RUN_PATH
        assert page.text_content(".explore-page h1") == "Activation field"
        assert page.errors == []
    finally:
        context.close()


def test_hash_routes_show_placeholders_with_lane_names_and_an_explained_not_found(browser, fake_server) -> None:
    context, page = _open(browser, fake_server)
    try:
        _navigate_to_hash(page, "#/runs")
        page.wait_for_selector(".placeholder-page h1:has-text('Runs')")
        assert "lane C" in page.text_content(".placeholder-page .empty-state")
        assert page.get_attribute("#left-nav a[data-route-name='runs']", "aria-current") == "page"
        assert page.get_attribute("#left-nav a[data-route-name='explore']", "aria-current") is None

        _navigate_to_hash(page, "#/research/failure-browser")
        page.wait_for_selector("main#page-root[data-page='research'] h1:has-text('Research')")

        _navigate_to_hash(page, "#/no-such-page")
        page.wait_for_selector(".placeholder-page h1:has-text('Page not found')")
        assert "no-such-page" in page.text_content(".placeholder-page .empty-state")
        assert page.errors == []
    finally:
        context.close()


def test_left_navigation_moves_focus_with_arrow_home_and_end_keys(browser, fake_server) -> None:
    context, page = _open(browser, fake_server, hash_text="#/home")
    try:
        page.wait_for_selector("#left-nav a[data-route-name='home']")
        page.focus("#left-nav a[data-route-name='home']")
        page.keyboard.press("ArrowDown")
        assert page.evaluate("() => document.activeElement.dataset.routeName") == "explore"
        page.keyboard.press("End")
        assert page.evaluate("() => document.activeElement.dataset.routeName") == "guide"
        page.keyboard.press("Home")
        assert page.evaluate("() => document.activeElement.dataset.routeName") == "home"
        page.keyboard.press("ArrowUp")
        assert page.evaluate("() => document.activeElement.dataset.routeName") == "guide"
    finally:
        context.close()


def test_guide_drawer_opens_with_question_mark_and_closes_with_escape(browser, fake_server) -> None:
    context, page = _open(browser, fake_server, hash_text="#/home")
    try:
        page.wait_for_selector("#glossary-drawer", state="attached")
        assert page.is_hidden("#glossary-drawer")
        page.keyboard.press("?")
        assert page.is_visible("#glossary-drawer")
        assert page.get_attribute("#glossary-toggle-btn", "aria-expanded") == "true"
        page.keyboard.press("Escape")
        assert page.is_hidden("#glossary-drawer")
    finally:
        context.close()


def test_theme_toggle_cycles_and_remembers_the_choice(browser, fake_server) -> None:
    context, page = _open(browser, fake_server, hash_text="#/home")
    try:
        page.wait_for_selector("#theme-toggle-btn")
        assert page.text_content("#theme-toggle-btn") == "Theme: System"
        page.click("#theme-toggle-btn")
        assert page.text_content("#theme-toggle-btn") == "Theme: Light"
        assert page.get_attribute("html", "data-theme") == "light"
        page.reload(wait_until="domcontentloaded")
        page.wait_for_selector("#theme-toggle-btn")
        assert page.get_attribute("html", "data-theme") == "light"
        assert page.text_content("#theme-toggle-btn") == "Theme: Light"
    finally:
        context.close()


def test_running_jobs_badge_counts_active_jobs_from_the_api(browser, fake_server) -> None:
    fake_server.create_job("demo.slow_compute", {})
    context, page = _open(browser, fake_server, hash_text="#/home")
    try:
        page.wait_for_selector("#running-jobs-badge:has-text('1 active job')", timeout=10000)
        assert page.is_visible("#running-jobs-badge")
        assert page.get_attribute("#running-jobs-badge", "href") == "#/jobs"
    finally:
        context.close()


def test_action_form_labels_collect_values_and_submit_a_job(browser, fake_server) -> None:
    context, page = _open(browser, fake_server)
    try:
        _inject_component(page, "#/jobs", _action_panel_script("demo.instant_table"))
        page.wait_for_selector("form.action-form")
        assert page.get_by_label("Label (required)").count() == 1
        assert page.get_by_label("Epsilon").count() == 1
        assert page.get_attribute("form.action-form input[type='text']", "aria-describedby") is not None
        page.get_by_label("Label (required)").fill("shell check")
        page.get_by_role("button", name="Run").click()
        page.wait_for_selector("section.job-console [data-job-state='succeeded']", timeout=10000)
        submitted = fake_server.post_bodies_by_path["/api/jobs"][-1]
        assert submitted == {"action_id": "demo.instant_table", "parameters": {"label": "shell check"}, "confirmed": False}
        assert page.locator(".result-table-wrap table th").all_text_contents() == ["metric", "value"]
        assert "shell check" in page.locator(".result-table-wrap").text_content()
        assert page.errors == []
    finally:
        context.close()


def test_server_400_names_the_field_and_moves_focus_to_it(browser, fake_server) -> None:
    context, page = _open(browser, fake_server)
    try:
        _inject_component(page, "#/jobs", _action_panel_script("demo.instant_table"))
        page.wait_for_selector("form.action-form")
        page.get_by_role("button", name="Run").click()
        error_text = page.wait_for_selector(".form-field[data-parameter-name='label'] .field-error:not([hidden])")
        assert "label is required" in error_text.text_content()
        assert page.get_attribute(".form-field[data-parameter-name='label'] input", "aria-invalid") == "true"
        assert fake_server.jobs == {}
    finally:
        context.close()


def test_client_refuses_text_that_is_not_a_number_inside_the_advanced_fold(browser, fake_server) -> None:
    context, page = _open(browser, fake_server)
    try:
        _inject_component(page, "#/jobs", _action_panel_script("demo.instant_table"))
        page.wait_for_selector("form.action-form")
        page.get_by_label("Label (required)").fill("x")
        page.click("details.advanced-fields summary")
        page.get_by_label("Epsilon").fill("abc")
        page.get_by_role("button", name="Run").click()
        message = page.wait_for_selector(".form-field[data-parameter-name='epsilon'] .field-error:not([hidden])")
        assert '"abc" is not a number' in message.text_content()
        assert page.get_attribute("details.advanced-fields", "open") is not None
        assert "/api/jobs" not in fake_server.post_bodies_by_path
    finally:
        context.close()


def test_destructive_action_asks_first_and_cancel_sends_nothing(browser, fake_server) -> None:
    context, page = _open(browser, fake_server)
    try:
        _inject_component(page, "#/jobs", _action_panel_script("demo.destructive"))
        page.wait_for_selector("form.action-form button[type='submit']")
        page.get_by_role("button", name="Run").click()
        page.wait_for_selector("[data-confirm-dialog][open]")
        assert page.text_content("[data-confirm-dialog] h2") == "Run Delete demo files?"
        assert "Deletes build/demo/ and everything inside it." in page.text_content("[data-confirm-dialog] p")
        page.click("[data-confirm-cancel]")
        page.wait_for_selector("[data-confirm-dialog]", state="detached")
        assert "/api/jobs" not in fake_server.post_bodies_by_path

        page.get_by_role("button", name="Run").click()
        page.wait_for_selector("[data-confirm-dialog][open]")
        page.click("[data-confirm-accept]")
        page.wait_for_selector("section.job-console [data-job-state='succeeded']", timeout=10000)
        assert fake_server.post_bodies_by_path["/api/jobs"][-1]["confirmed"] is True
    finally:
        context.close()


def test_cancel_button_stops_a_running_job_and_says_so_in_words(browser, fake_server) -> None:
    context, page = _open(browser, fake_server)
    try:
        _inject_component(page, "#/jobs", _action_panel_script("demo.slow_compute"))
        page.wait_for_selector("form.action-form")
        page.get_by_role("button", name="Run").click()
        page.wait_for_selector("[data-confirm-dialog][open]")
        page.click("[data-confirm-accept]")
        page.wait_for_selector("section.job-console [data-job-state='running']", timeout=10000)
        page.wait_for_selector("section.job-console .job-last-line:has-text('Last line: step')", timeout=10000)
        assert page.is_visible("section.job-console .job-elapsed")
        page.click("[data-job-cancel]")
        page.wait_for_selector("section.job-console [data-job-state='cancelled']", timeout=10000)
        assert "Stopped before it finished" in page.text_content("section.job-console .job-state-announcement")
        assert page.is_disabled("[data-job-cancel]")
    finally:
        context.close()


def test_reopening_the_page_reattaches_to_a_running_job_with_its_full_log(browser, fake_server) -> None:
    job = fake_server.create_job("demo.slow_compute", {})
    context, page = _open(browser, fake_server)
    try:
        _inject_component(page, "#/jobs", f"""
            const consoleModule = await import('/components/job_console.js');
            window.__unmountConsole = consoleModule.renderJobConsoleForJob(document.getElementById('test-host'), '{job["job_id"]}');
        """)
        page.wait_for_selector("[data-job-log]:has-text('step 1 of')", timeout=10000)
        page.reload(wait_until="domcontentloaded")
        _inject_component(page, "#/jobs", f"""
            const consoleModule = await import('/components/job_console.js');
            window.__unmountConsole = consoleModule.renderJobConsoleForJob(document.getElementById('test-host'), '{job["job_id"]}');
        """)
        page.wait_for_selector("[data-job-log]:has-text('step 1 of')", timeout=10000)
        assert page.locator("section.job-console [data-job-state]").text_content() == "running"
        fake_server.cancel_job(job["job_id"])
    finally:
        context.close()


def test_when_the_event_stream_fails_the_console_keeps_working_by_polling(browser, fake_server) -> None:
    fake_server.event_stream_disabled = True
    context, page = _open(browser, fake_server)
    try:
        _inject_component(page, "#/jobs", _action_panel_script("demo.instant_table"))
        page.wait_for_selector("form.action-form")
        page.get_by_label("Label (required)").fill("polling")
        page.get_by_role("button", name="Run").click()
        page.wait_for_selector("section.job-console [data-job-state='succeeded']", timeout=15000)
        assert page.is_visible("[data-job-log]")
    finally:
        context.close()


def test_result_text_from_model_output_is_inserted_as_text_not_html(browser, fake_server) -> None:
    context, page = _open(browser, fake_server)
    try:
        _inject_component(page, "#/jobs", """
            const resultModule = await import('/components/result_renderers.js');
            const hostileText = '<img src=x onerror="window.__xssRan = true"><b>bold</b>';
            resultModule.renderJobResult(document.getElementById('test-host'), {
              title: 'Hostile', state: 'succeeded', exit_code: 0,
              result: { renderer: 'markdown', parsed: hostileText, artifacts: [] },
            });
        """)
        page.wait_for_selector("pre.markdown-text")
        assert page.evaluate("() => window.__xssRan === undefined")
        assert page.locator("#test-host img").count() == 0
        assert page.locator("pre.markdown-text").text_content() == '<img src=x onerror="window.__xssRan = true"><b>bold</b>'
    finally:
        context.close()


def test_run_picker_shows_empty_and_failed_states_as_text(browser, fake_server) -> None:
    context, page = _open(browser, fake_server)
    try:
        _inject_component(page, "#/jobs", """
            const pickerModule = await import('/components/run_picker.js');
            window.__picker = pickerModule.createRunPicker(document.getElementById('test-host'), {});
        """)
        page.wait_for_selector("#test-host p[role='status']:has-text('No saved runs yet')")
        fake_server.runs_endpoint_failing = True
        page.click("#test-host button:has-text('Refresh runs')")
        page.wait_for_selector("#test-host .field-error:has-text('Could not list saved runs')")
        assert "Check the server terminal" in page.text_content("#test-host .field-error")
    finally:
        context.close()


def test_quit_asks_for_confirmation_and_then_posts_shutdown(browser, fake_server) -> None:
    context, page = _open(browser, fake_server, hash_text="#/home")
    try:
        page.wait_for_selector("#quit-button")
        page.click("#quit-button")
        page.wait_for_selector("[data-confirm-dialog][open]")
        assert "stops the local server" in page.text_content("[data-confirm-dialog] p")
        page.click("[data-confirm-cancel]")
        page.wait_for_selector("[data-confirm-dialog]", state="detached")
        assert fake_server.shutdown_requests == 0
        page.click("#quit-button")
        page.wait_for_selector("[data-confirm-dialog][open]")
        page.click("[data-confirm-accept]")
        page.wait_for_selector("[data-server-stopped] p:has-text('has stopped')")
        assert page.text_content("[data-server-stopped] h1") == "Server stopped"
        assert fake_server.shutdown_requests == 1
    finally:
        context.close()


def test_api_client_sends_the_session_token_and_the_server_refuses_requests_without_it(browser, fake_server) -> None:
    context, page = _open(browser, fake_server, hash_text="#/home")
    try:
        page.wait_for_selector("#left-nav")
        active_run_path = page.evaluate("async () => (await (await import('/api.js')).apiClient.getServerState()).active_run_path")
        assert active_run_path == ACTIVE_RUN_PATH
        status, message = page.evaluate("""async () => {
            const response = await fetch('/api/server/state');
            return [response.status, (await response.json()).error];
        }""")
        assert status == 403
        assert message.startswith("The session token is missing or wrong")
    finally:
        context.close()


def test_dom_hook_contract_from_interfaces_section_8_is_present(browser, fake_server) -> None:
    """INTERFACES.md section 8: the attributes lane G's e2e and visual tests select on."""
    context, page = _open(browser, fake_server)
    try:
        page.wait_for_selector("#run-status")
        assert page.get_attribute("main#page-root", "data-page") == "explore"
        _navigate_to_hash(page, "#/runs")
        page.wait_for_selector("main#page-root[data-page='runs']")
        _inject_component(page, "#/jobs", _action_panel_script("demo.destructive") + """
            const pickerHost = document.createElement('div');
            document.getElementById('page-root').append(pickerHost);
            const pickerModule = await import('/components/run_picker.js');
            window.__picker = pickerModule.createRunPicker(pickerHost, {});
        """)
        page.wait_for_selector("main#page-root[data-page='jobs']")
        assert page.get_attribute("[data-action-id]", "data-action-id") == "demo.destructive"
        assert page.locator("[data-action-id] h3").text_content() == "Delete demo files"
        page.wait_for_selector("select[data-run-picker]")
        page.click("[data-action-id] button[type='submit']")
        assert page.locator("[data-confirm-dialog][open] [data-confirm-accept]").count() == 1
        assert page.locator("[data-confirm-dialog][open] [data-confirm-cancel]").count() == 1
        page.click("[data-confirm-cancel]")
        page.wait_for_selector("[data-confirm-dialog]", state="detached")
        page.click("[data-action-id] button[type='submit']")
        page.click("[data-confirm-accept]")
        page.wait_for_selector("[data-job-id][data-job-id]")
        assert page.get_attribute("[data-job-id]", "data-job-id").startswith("job-")
        page.wait_for_selector("[data-job-state='succeeded']", timeout=15000)
        assert page.get_attribute("[data-job-result]", "data-job-result") == ""
        assert page.locator("[data-job-log]").count() == 1
        assert page.locator("[data-toast]").count() >= 1
    finally:
        context.close()


@pytest.mark.parametrize("viewport", [(390, 844)])
def test_phone_width_has_no_horizontal_page_scroll_on_shell_pages(browser, fake_server, viewport) -> None:
    fake_server.create_job("demo.instant_table", {"label": "wide"})
    context, page = _open(browser, fake_server, hash_text="#/home", viewport=viewport)
    try:
        for hash_text in ("#/home", "#/jobs", "#/setup"):
            _navigate_to_hash(page, hash_text)
            page.wait_for_selector("#left-nav a[aria-current='page']")
            overflow = page.evaluate("() => document.documentElement.scrollWidth - document.documentElement.clientWidth")
            assert overflow <= 0, f"{hash_text} is {overflow}px wider than the phone viewport"
    finally:
        context.close()


def test_every_theme_token_is_defined_for_light_and_dark(browser, fake_server) -> None:
    context, page = _open(browser, fake_server, hash_text="#/home")
    try:
        page.wait_for_selector("#left-nav")
        css = (VIEWER_ROOT / "viewer.css").read_text(encoding="utf-8")
        for token in ("--bg", "--panel", "--ink", "--muted", "--line", "--acid", "--focus-ring"):
            assert css.count(f"{token}:") >= 3, f"{token} must be defined for default dark, system light and forced light"
        assert "@media (prefers-color-scheme: light)" in css
        assert ':root[data-theme="light"]' in css
    finally:
        context.close()


@pytest.mark.skipif(not os.environ.get("FFN_GUI_REAL_SERVER_SHELL"),
                    reason="needs the backend lane's static viewer routes and /api/jobs: set FFN_GUI_REAL_SERVER_SHELL=1 "
                           "after integrate/ffn-gui has the backend lane merged")
def test_real_observatory_server_serves_the_shell_and_explore(browser, tmp_path) -> None:
    from tools.ffn_observatory.server import create_server

    runs_root = tmp_path / "runs"
    runs_root.mkdir()
    server = create_server(runs_root, port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    context = browser.new_context()
    page = context.new_page()
    page.errors = []
    page.on("pageerror", lambda error: page.errors.append(str(error)))
    try:
        page.goto(f"http://127.0.0.1:{server.server_port}/", wait_until="domcontentloaded")
        page.wait_for_selector("#run-status:has-text('No saved runs')", timeout=15000)
        assert page.locator("#left-nav a[data-route-name]").count() == 9
        assert page.errors == []
    finally:
        context.close()
        server.shutdown()
        thread.join(timeout=2)
        server.server_close()
