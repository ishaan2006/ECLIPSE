"""No-commands end-to-end test of the FFN Observatory GUI (lane G, item 3; Playwright, marker ``browser``).

The test starts ``./observatory.sh --yes --no-browser`` from a clean ``build/ffn_observatory/`` and then uses ONLY the
browser: it never runs a CLI itself. Steps follow docs/ffn_observatory/QUICKSTART.md (A2 fixture, A3 run A, A8 run B,
A5 verify, A6 inspect, compare, export CSV, bundle create and validate), then the custom prompt (skipped with the
missing path named, when no trained checkpoint or tokenizer exists), then playback on Explore, then one research tool.

Assumptions this test makes about the GUI (lanes B-F). If one is not true the test fails with a message naming it:
- every action panel's root element carries ``data-action-id="<action_id>"`` and shows the action title as a heading;
- form controls are labelled with the registry parameter ``label`` (``get_by_label``);
- the submit button in a panel is named "Run"; a confirmation dialog's last button confirms;
- a job's state badge text is exactly ``succeeded``, ``failed``, ``cancelled`` or ``interrupted``;
- Explore (``#/explore``) uses the ids in viewer/index.html (``run-select``, ``playback-panel``, ``playback-next``).

Run with: ``make -C tests browser`` (or ``.venv/bin/pytest -q -m browser tests/test_ffn_gui_browser_e2e.py``).
"""

from __future__ import annotations

import time
from collections.abc import Iterator
from pathlib import Path

import pytest

from tests.ffn_gui_support import (
    REPOSITORY_ROOT,
    clean_observatory_build_directories,
    gui_backend_skip_reason,
    load_registered_actions,
    observatory_launcher_skip_reason,
    observatory_route_url,
    start_observatory_launcher,
    stop_observatory_launcher,
)

pytestmark = pytest.mark.browser
sync_api = pytest.importorskip("playwright.sync_api")

LAUNCHER_SKIP_REASON = observatory_launcher_skip_reason() or gui_backend_skip_reason()
requires_launcher = pytest.mark.skipif(LAUNCHER_SKIP_REASON is not None, reason=LAUNCHER_SKIP_REASON or "")

QUICKSTART_OUTPUT_DIRECTORY = "build/ffn_observatory/quickstart-offline"
FIXTURE_DIRECTORY = f"{QUICKSTART_OUTPUT_DIRECTORY}/fixture"
RUN_A_DIRECTORY = f"{QUICKSTART_OUTPUT_DIRECTORY}/run-a"
RUN_B_DIRECTORY = f"{QUICKSTART_OUTPUT_DIRECTORY}/run-b"
BUNDLE_PATH = f"{QUICKSTART_OUTPUT_DIRECTORY}/run-a-bundle.zip"
CSV_PATH = f"{QUICKSTART_OUTPUT_DIRECTORY}/run-a-neurons.csv"
CUSTOM_PROMPT_CHECKPOINT = Path("build/S3-T19b/student_best.pt")
CUSTOM_PROMPT_TOKENIZER = Path("datasets/stage3_tok_v1/tok_v1.model")
ROUTE_BY_CATEGORY = {
    "runs": "#/runs", "prompt_lab": "#/prompt-lab", "research": "#/research",
    "experiments": "#/experiments", "setup": "#/setup",
}
JOB_TERMINAL_STATE_TEXTS = ("succeeded", "failed", "cancelled", "interrupted")
JOB_TIMEOUT_MILLISECONDS = 900_000
CDN_URL_PREFIX = "https://cdn.jsdelivr.net"


@pytest.fixture(scope="module")
def observatory_url() -> Iterator[str]:
    if LAUNCHER_SKIP_REASON is not None:
        pytest.skip(LAUNCHER_SKIP_REASON)
    clean_observatory_build_directories("ffn_observatory")
    launcher = start_observatory_launcher()
    try:
        yield launcher.url
    finally:
        stop_observatory_launcher(launcher)


@pytest.fixture(scope="module")
def browser_instance() -> Iterator[object]:
    with sync_api.sync_playwright() as playwright:
        browser = playwright.chromium.launch(headless=True)
        yield browser
        browser.close()


def _action_satisfying(actions: dict, capability_id: str):
    matches = sorted((action for action in actions.values() if capability_id in action.satisfies_capability_ids),
                     key=lambda action: action.action_id)
    if not matches:
        raise AssertionError(f"no registered action satisfies {capability_id}; the GUI cannot run it")
    return matches[0]


def _parameter_for_key(action, key: str):
    for parameter in action.parameters:
        if key in (parameter.cli_flag, parameter.name):
            return parameter
    raise AssertionError(f"{action.action_id} has no parameter with flag or name {key!r}")


def _fill_action_form(page, action, values_by_flag_or_name: dict[str, object]) -> None:
    panel = page.locator(f'[data-action-id="{action.action_id}"]')
    if panel.count() == 0:
        raise AssertionError(f"no action panel with data-action-id={action.action_id!r} on {page.url}")
    for key, value in values_by_flag_or_name.items():
        parameter = _parameter_for_key(action, key)
        control = panel.get_by_label(parameter.label, exact=True)
        if parameter.advanced and control.count() == 0:
            panel.get_by_text("Advanced", exact=True).click()
        if parameter.kind.value == "enum":
            control.select_option(str(value))
        elif parameter.kind.value == "boolean":
            if value:
                control.check()
        else:
            control.fill(str(value))


def _wait_for_terminal_job_state(state_locator, timeout_milliseconds: int) -> str:
    """Poll the badge's text until it is one of the terminal job states (QUICKSTART and the GUI guide name them)."""
    deadline_seconds = timeout_milliseconds / 1000
    started = time.monotonic()
    while time.monotonic() - started < deadline_seconds:
        text = state_locator.text_content().strip()
        if text in JOB_TERMINAL_STATE_TEXTS:
            return text
        time.sleep(1.0)
    raise AssertionError(f"job did not reach a terminal state within {deadline_seconds:.0f} s")


def _run_action_through_gui(page, url: str, action, values_by_flag_or_name: dict[str, object]) -> str:
    """Open the action's page, fill its form, press Run, confirm if asked, wait for a terminal job state."""
    page.goto(observatory_route_url(url, ROUTE_BY_CATEGORY[action.category.value]))
    _fill_action_form(page, action, values_by_flag_or_name)
    panel = page.locator(f'[data-action-id="{action.action_id}"]')
    panel.get_by_role("button", name="Run", exact=True).click()
    if action.requires_confirmation:
        dialog = page.get_by_role("dialog")
        dialog.wait_for(timeout=30_000)
        dialog.get_by_role("button").last.click()
    panel.locator("[data-job-state]").first.wait_for(timeout=60_000)
    state_text = _wait_for_terminal_job_state(panel.locator("[data-job-state]").first, JOB_TIMEOUT_MILLISECONDS)
    if state_text != "succeeded":
        log_text = panel.locator("[data-job-log]").first.text_content() if panel.locator("[data-job-log]").count() else ""
        raise AssertionError(f"{action.action_id} ended {state_text!r}; job log tail:\n{log_text[-2000:]}")
    return state_text


@pytest.fixture()
def page(browser_instance, observatory_url: str):
    context = browser_instance.new_context(viewport={"width": 1280, "height": 800})
    context.route(f"{CDN_URL_PREFIX}/**", lambda route: route.abort())
    page = context.new_page()
    yield page
    context.close()


@requires_launcher
def test_full_investigation_runs_through_the_gui_only(page, observatory_url: str) -> None:
    actions = load_registered_actions()
    page.goto(observatory_route_url(observatory_url, "#/home"))
    page.locator("#page-root").wait_for(timeout=30_000)

    # QUICKSTART A2: offline fixture (tiny seeded model; not a trained model)
    _run_action_through_gui(page, observatory_url, _action_satisfying(actions, "cli:tools.ffn_observatory.quickstart_fixture"),
                            {"--output-directory": FIXTURE_DIRECTORY})

    # QUICKSTART A3 and A8: collect run A and run B
    collect_action = _action_satisfying(actions, "cli:tools.ffn_observatory:collect")
    collect_common = {"--adapter": "stage3-sequence", "--config": f"{FIXTURE_DIRECTORY}/config.json",
                      "--input": f"{FIXTURE_DIRECTORY}/records.jsonl",
                      "--input-provenance": f"{FIXTURE_DIRECTORY}/input_provenance.json",
                      "--device": "cpu", "--epsilon": "0", "--batch-size": "2"}
    _run_action_through_gui(page, observatory_url, collect_action,
                            {**collect_common, "--checkpoint": f"{FIXTURE_DIRECTORY}/state_a.pt",
                             "--output": RUN_A_DIRECTORY})
    _run_action_through_gui(page, observatory_url, collect_action,
                            {**collect_common, "--checkpoint": f"{FIXTURE_DIRECTORY}/state_b.pt",
                             "--output": RUN_B_DIRECTORY})

    # QUICKSTART A5 verify, A6 inspect one bank, compare, export CSV
    _run_action_through_gui(page, observatory_url, _action_satisfying(actions, "cli:tools.ffn_observatory:verify"),
                            {"--run": RUN_A_DIRECTORY})
    _run_action_through_gui(page, observatory_url, _action_satisfying(actions, "cli:tools.ffn_observatory:inspect"),
                            {"--run": RUN_A_DIRECTORY, "--bank": "layer:0/routed:0", "--limit": "4"})
    _run_action_through_gui(page, observatory_url, _action_satisfying(actions, "cli:tools.ffn_observatory:compare"),
                            {"--left": RUN_A_DIRECTORY, "--right": RUN_B_DIRECTORY})
    _run_action_through_gui(page, observatory_url, _action_satisfying(actions, "cli:tools.ffn_observatory:export"),
                            {"--run": RUN_A_DIRECTORY, "--format": "csv", "--output": CSV_PATH})

    # Bundle create, then validate it
    _run_action_through_gui(page, observatory_url, _action_satisfying(actions, "cli:tools.ffn_observatory:bundle.create"),
                            {"--run": RUN_A_DIRECTORY, "--output": BUNDLE_PATH})
    _run_action_through_gui(page, observatory_url, _action_satisfying(actions, "cli:tools.ffn_observatory:bundle.validate"),
                            {"--bundle": BUNDLE_PATH})

    # Playback on Explore: pick run A, step one token forward
    page.goto(observatory_route_url(observatory_url, "#/explore"))
    page.locator("#run-select option", has_text="run-a").first.wait_for(state="attached", timeout=60_000)
    run_a_option_label = page.locator("#run-select option", has_text="run-a").first.text_content()
    page.select_option("#run-select", label=run_a_option_label)
    playback_panel = page.locator("#playback-panel")
    playback_panel.wait_for(state="visible", timeout=60_000)
    position_before = page.locator("#playback-pos-label").text_content()
    page.locator("#playback-next").click()
    assert page.locator("#playback-pos-label").text_content() != position_before

    # One research tool: the first registered read-only, instant research action without required parameters
    research_candidates = sorted(
        (action for action in actions.values()
         if action.category.value == "research" and action.side_effect_class.value == "read_only"
         and action.runtime_class.value == "instant" and not any(p.required for p in action.parameters)),
        key=lambda action: action.action_id)
    if not research_candidates:
        pytest.skip("no read-only, instant research action without required parameters is registered")
    _run_action_through_gui(page, observatory_url, research_candidates[0], {})


@requires_launcher
def test_custom_prompt_observation_needs_a_checkpoint_and_tokenizer(page, observatory_url: str) -> None:
    missing_paths = [str(path) for path in (CUSTOM_PROMPT_CHECKPOINT, CUSTOM_PROMPT_TOKENIZER)
                     if not (REPOSITORY_ROOT / path).is_file()]
    if missing_paths:
        pytest.skip(f"custom prompt not run: these files are absent on this machine: {', '.join(missing_paths)}")
    actions = load_registered_actions()
    prompt_action = _action_satisfying(actions, "script:observe_prompt.sh")
    _run_action_through_gui(page, observatory_url, prompt_action, {"prompt": "Can you compute 25 * 4?"})


@requires_launcher
def test_every_gui_page_loads_and_shows_its_empty_or_loaded_state(page, observatory_url: str) -> None:
    for route in ("#/home", "#/explore", "#/runs", "#/prompt-lab", "#/research", "#/experiments", "#/jobs",
                  "#/setup", "#/guide"):
        page.goto(observatory_route_url(observatory_url, route))
        page.locator("main#page-root").wait_for(timeout=30_000)
        # Pages mount after their module loads, so wait for text to appear rather than reading an empty root.
        page.wait_for_function(
            "() => { const root = document.querySelector('#page-root');"
            " return root && root.textContent.trim().length > 0 && !root.textContent.includes('Loading'); }",
            timeout=30_000)
        assert page.locator("#page-root").text_content().strip(), f"{route} rendered no text"

