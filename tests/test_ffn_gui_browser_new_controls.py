"""Browser tests for the new form controls in the FFN Observatory viewer: path suggestions, New folder, bank suggestions.

The page is the real viewer (tools/ffn_observatory/viewer) served by FakeObservatoryServer from the shell test file. This
file adds what the new controls need on top of that fake: the folder browser (GET /api/fs/list), the folder maker
(POST /api/fs/mkdir, with a switchable refusal), the banks of one saved run (GET /api/runs/<id>), and one action whose
parameters are the four new kinds (existing_path_in_repo, new_output_path_in_build, run_directory, bank_identifier).

Run with: .venv/bin/python -m pytest -q -m browser tests/test_ffn_gui_browser_new_controls.py   (needs Chromium for Playwright)
"""

from __future__ import annotations

from urllib.parse import parse_qs, urlparse

import pytest

from tests import (
    test_ffn_gui_browser_shell as shell,  # the shell file owns the fake API, the viewer serving and the browser fixture
)
from tests.test_ffn_gui_browser_shell import (
    ACTION_FIXTURES,
    FakeObservatoryServer,
    _action,
    _action_panel_script,
    _navigate_to_hash,
    _open,
    _parameter,
)

browser = shell.browser  # the Chromium fixture, registered in this module under its name

pytestmark = pytest.mark.browser
pytest.importorskip("playwright.sync_api")

PATH_CONTROLS_ACTION_ID = "demo.path_controls"
PATH_CONTROLS_ACTION = _action(PATH_CONTROLS_ACTION_ID, "Path controls", parameters=[
    _parameter("source_folder", "Source folder", "existing_path_in_repo", help_text="A file or folder in the repository."),
    _parameter("output_folder", "Output folder", "new_output_path_in_build", default="build/", help_text="Goes inside build/."),
    _parameter("run_folder", "Run folder", "run_directory", help_text="A saved run folder."),
    _parameter("bank", "Bank", "bank_identifier", help_text="A bank of the typed run."),
])
FOLDER_ENTRIES_BY_LISTED_PATH = {
    "": [{"name": "build", "kind": "directory"}, {"name": "tools", "kind": "directory"}, {"name": "README.md", "kind": "file"}],
    "build": [{"name": "fixture-run", "kind": "directory"}, {"name": "notes.txt", "kind": "file"}],
    "tools": [{"name": "ffn_observatory", "kind": "directory"}],
}
BANKS_BY_RUN_ID = {"run-fixture": [{"bank_identifier": "bank_alpha"}, {"bank_identifier": "bank_beta"}]}
OUTPUT_FIELD = ".form-field[data-parameter-name='output_folder']"
SOURCE_FIELD = ".form-field[data-parameter-name='source_folder']"
RUN_FIELD = ".form-field[data-parameter-name='run_folder']"
BANK_FIELD = ".form-field[data-parameter-name='bank']"


class FakeObservatoryWithFolderRoutes(FakeObservatoryServer):
    """The shell fake plus the folder, mkdir, run-banks routes and the path-controls action. Tests set the attributes."""

    def __init__(self) -> None:
        super().__init__()
        self.mkdir_refusal: tuple[int, str, str] | None = None  # (status, code, message) answered to every mkdir

    def _handler_class(self):
        base_handler = super()._handler_class()
        server = self

        class Handler(base_handler):
            def _token_or_refuse(self) -> bool:
                if self._token_is_valid():
                    return True
                self._send_error(403, "The session token is missing or wrong. Reload the page from the URL printed by observatory.sh.", "missing_session_token")
                return False

            def do_GET(self) -> None:
                path = urlparse(self.path).path
                if path == "/api/actions":
                    if self._token_or_refuse():
                        self._send_json(200, {"actions": ACTION_FIXTURES + [PATH_CONTROLS_ACTION], "categories": ["runs"]})
                elif path == "/api/fs/list":
                    if not self._token_or_refuse():
                        return
                    listed_folder = parse_qs(urlparse(self.path).query).get("path", [""])[0]
                    entries = FOLDER_ENTRIES_BY_LISTED_PATH.get(listed_folder)
                    if entries is None:
                        self._send_error(400, f"No folder {listed_folder!r} in the fixture repository.", "path_missing")
                    else:
                        self._send_json(200, {"path": listed_folder, "entries": entries})
                elif path.startswith("/api/runs/") and path.count("/") == 3:
                    run_id = path.rsplit("/", 1)[1]
                    self._send_json(200, {"run_id": run_id, "banks": BANKS_BY_RUN_ID.get(run_id, [])})
                else:
                    super().do_GET()

            def do_POST(self) -> None:
                path = urlparse(self.path).path
                if path != "/api/fs/mkdir":
                    super().do_POST()
                    return
                if self.headers.get("Content-Type", "") != "application/json":
                    self._send_error(415, "POST bodies must be application/json.", "unsupported_media_type")
                    return
                if not self._token_or_refuse():
                    return
                body = self._read_json_body()
                server.post_bodies_by_path.setdefault(path, []).append(body)
                if server.mkdir_refusal is not None:
                    status, code, message = server.mkdir_refusal
                    self._send_error(status, message, code)
                    return
                self._send_json(201, {"status": "created", "path": body["path"]})

        return Handler


@pytest.fixture()
def folder_server():
    server = FakeObservatoryWithFolderRoutes()
    server.start()
    try:
        yield server
    finally:
        server.stop()


def _open_path_controls_form(browser_instance, server):
    """Opens the real Jobs page, waits for its heading, then mounts the path-controls action panel into a host inside it.

    The shell's _inject_component waits for a placeholder page, and every route has a real page now, so it cannot be used.
    """
    context, page = _open(browser_instance, server)
    _navigate_to_hash(page, "#/jobs")
    page.wait_for_selector("main#page-root[data-page='jobs'] h1:has-text('Jobs')")
    page.evaluate("""async () => {
        document.querySelector('#page-root').replaceChildren();
        const host = document.createElement('div');
        host.id = 'test-host';
        document.querySelector('#page-root').append(host);
    }""")
    page.evaluate("async () => { " + _action_panel_script(PATH_CONTROLS_ACTION_ID) + " }")
    page.wait_for_selector("form.action-form")
    return context, page


def _suggestion_texts(page, field_selector: str) -> list[str]:
    return page.eval_on_selector_all(f"{field_selector} [role='listbox'] [role='option']", "options => options.map((option) => option.textContent)")


def _create_folder_from_output_field(page, typed_name: str) -> None:
    page.click(f"{OUTPUT_FIELD} button:has-text('New folder…')")
    page.fill(f"{OUTPUT_FIELD} .new-folder-panel input", typed_name)
    page.click(f"{OUTPUT_FIELD} .new-folder-panel button:has-text('Create folder')")


def test_path_field_offers_folder_suggestions_with_a_trailing_slash(browser, folder_server) -> None:
    context, page = _open_path_controls_form(browser, folder_server)
    try:
        page.fill(f"{SOURCE_FIELD} input", "bu")
        page.wait_for_selector(f"{SOURCE_FIELD} [role='listbox'] [role='option']:text-is('build/')", state="visible", timeout=5000)
        # Only "build" starts with "bu"; the folder is offered with "/" so typing can go on inside it.
        assert _suggestion_texts(page, SOURCE_FIELD) == ["build/"]
        assert page.errors == []
    finally:
        context.close()


def test_new_folder_button_creates_the_folder_and_fills_the_output_field(browser, folder_server) -> None:
    context, page = _open_path_controls_form(browser, folder_server)
    try:
        _create_folder_from_output_field(page, "run_one")
        page.wait_for_selector("#toast-region [data-toast='success']:has-text('Created folder build/run_one')", timeout=5000)
        assert folder_server.post_bodies_by_path["/api/fs/mkdir"] == [{"path": "build/run_one"}]
        assert page.input_value(f"{OUTPUT_FIELD} input") == "build/run_one/"
        assert page.locator("#toast-region [data-toast='error']").count() == 0
        assert page.errors == []
    finally:
        context.close()


def test_server_refusal_for_a_new_folder_shows_the_message_next_to_the_field(browser, folder_server) -> None:
    folder_server.mkdir_refusal = (
        403, "folder_outside_build",
        "'tools/bad' is not inside build/. New folders can only be made inside build/, such as build/my_folder.",
    )
    context, page = _open_path_controls_form(browser, folder_server)
    try:
        page.fill(f"{OUTPUT_FIELD} input", "tools/")
        _create_folder_from_output_field(page, "bad")
        error_element = page.wait_for_selector(f"{OUTPUT_FIELD} .field-error:not([hidden])", timeout=5000)
        assert error_element.is_visible()
        assert "is not inside build/" in error_element.text_content()
        assert page.get_attribute(f"{OUTPUT_FIELD} input", "aria-invalid") == "true"
        assert folder_server.post_bodies_by_path["/api/fs/mkdir"] == [{"path": "tools/bad"}]
        assert page.locator("#toast-region [data-toast='success']").count() == 0
        assert page.input_value(f"{OUTPUT_FIELD} input") == "tools/"
        assert page.errors == []
    finally:
        context.close()


def test_enter_in_the_new_folder_name_creates_it_and_does_not_submit_the_action_form(browser, folder_server) -> None:
    context, page = _open_path_controls_form(browser, folder_server)
    try:
        page.click(f"{OUTPUT_FIELD} button:has-text('New folder…')")
        page.fill(f"{OUTPUT_FIELD} .new-folder-panel input", "enter_made")
        page.press(f"{OUTPUT_FIELD} .new-folder-panel input", "Enter")
        page.wait_for_selector("#toast-region [data-toast='success']:has-text('Created folder build/enter_made')", timeout=5000)
        # The success toast arrives after the key handler ran, so an implicit form submit would already have posted a job.
        assert folder_server.post_bodies_by_path["/api/fs/mkdir"] == [{"path": "build/enter_made"}]
        assert page.input_value(f"{OUTPUT_FIELD} input") == "build/enter_made/"
        assert "/api/jobs" not in folder_server.post_bodies_by_path
        assert page.is_hidden(f"{OUTPUT_FIELD} .new-folder-panel")
        assert page.errors == []
    finally:
        context.close()


def test_bank_suggestions_follow_the_saved_run_that_the_run_field_matches(browser, folder_server) -> None:
    folder_server.runs_list = [{"run_id": "run-fixture", "run_directory": "build/fixture-run", "result_label": "ok"}]
    context, page = _open_path_controls_form(browser, folder_server)
    try:
        page.fill(f"{RUN_FIELD} input", "build/fixture-run")
        page.wait_for_selector(f"{BANK_FIELD} [role='listbox'] [role='option']:text-is('bank_alpha')", state="attached", timeout=5000)
        page.click(f"{BANK_FIELD} input")  # the bank list opens when its own field is focused
        page.wait_for_selector(f"{BANK_FIELD} [role='listbox'] [role='option']:text-is('bank_alpha')", state="visible", timeout=5000)
        assert _suggestion_texts(page, BANK_FIELD) == ["bank_alpha", "bank_beta"]

        # A run path that matches no saved run clears the bank suggestions, so the field is plain text again.
        page.fill(f"{RUN_FIELD} input", "build/no-such-run")
        page.wait_for_function(
            "(selector) => document.querySelectorAll(selector).length === 0",
            arg=f"{BANK_FIELD} [role='listbox'] [role='option']",
            timeout=5000,
        )
        assert page.errors == []
    finally:
        context.close()
