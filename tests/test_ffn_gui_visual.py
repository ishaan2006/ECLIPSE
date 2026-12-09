"""Visual checks for every GUI page, light and dark, at 1280 x 800 and 390 px wide (lane G, item 4; marker ``browser``).

For each page, colour scheme and width this test:
- saves a full-page screenshot to ``build/ffn_gui_screens/<page>-<scheme>-<width>.png``;
- asserts there is no horizontal scroll (the page is no wider than its viewport);
- asserts there are no console errors and no uncaught page errors (CDN requests are blocked on purpose, so their
  failures are ignored; nothing else is);
- asserts every visible input, select and textarea has an accessible name: a ``<label for>``, a wrapping ``<label>``,
  ``aria-label``, ``aria-labelledby`` or ``title``.

Run with: ``make -C tests browser``. Skips with the explicit reason when the launcher or GUI backend is not merged.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest

from tests.ffn_gui_support import (
    GUI_PAGE_HASH_ROUTES,
    REPOSITORY_ROOT,
    clean_observatory_build_directories,
    gui_backend_skip_reason,
    observatory_launcher_skip_reason,
    observatory_route_url,
    start_observatory_launcher,
    stop_observatory_launcher,
)

pytestmark = pytest.mark.browser
sync_api = pytest.importorskip("playwright.sync_api")

SKIP_REASON = observatory_launcher_skip_reason() or gui_backend_skip_reason()
SCREENSHOT_DIRECTORY = REPOSITORY_ROOT / "build" / "ffn_gui_screens"
VIEWPORTS_BY_LABEL = {"desktop-1280": {"width": 1280, "height": 800}, "phone-390": {"width": 390, "height": 844}}
COLOUR_SCHEMES = ("light", "dark")
IGNORED_CONSOLE_ERROR_URL_PREFIXES = ("https://cdn.jsdelivr.net",)
IGNORED_CONSOLE_ERROR_TEXT_FRAGMENTS = ("favicon.ico",)

UNLABELLED_CONTROLS_SCRIPT = """
() => {
  const isVisible = (element) => element.getClientRects().length > 0;
  const hasAccessibleName = (element) => {
    if (element.id && document.querySelector(`label[for="${CSS.escape(element.id)}"]`)) return true;
    if (element.closest('label')) return true;
    if ((element.getAttribute('aria-label') || '').trim()) return true;
    if (element.getAttribute('aria-labelledby')) return true;
    if ((element.getAttribute('title') || '').trim()) return true;
    return false;
  };
  return Array.from(document.querySelectorAll('input, select, textarea'))
    .filter((element) => element.type !== 'hidden' && isVisible(element) && !hasAccessibleName(element))
    .map((element) => element.outerHTML.slice(0, 160));
}
"""


@pytest.fixture(scope="module")
def observatory_url() -> Iterator[str]:
    if SKIP_REASON is not None:
        pytest.skip(SKIP_REASON)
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


def _screenshot_path(route: str, colour_scheme: str, viewport_label: str) -> Path:
    route_slug = route.lstrip("#/").replace("/", "-") or "root"
    SCREENSHOT_DIRECTORY.mkdir(parents=True, exist_ok=True)
    return SCREENSHOT_DIRECTORY / f"{route_slug}-{colour_scheme}-{viewport_label}.png"


def _is_ignored_console_error(message) -> bool:
    location_url = message.location.get("url", "") if message.location else ""
    if any(location_url.startswith(prefix) for prefix in IGNORED_CONSOLE_ERROR_URL_PREFIXES):
        return True
    return any(fragment in message.text for fragment in IGNORED_CONSOLE_ERROR_TEXT_FRAGMENTS)


@pytest.mark.parametrize("viewport_label", list(VIEWPORTS_BY_LABEL))
@pytest.mark.parametrize("colour_scheme", COLOUR_SCHEMES)
@pytest.mark.parametrize("route", GUI_PAGE_HASH_ROUTES)
def test_page_is_readable_without_horizontal_scroll_or_console_errors(
    browser_instance, observatory_url: str, route: str, colour_scheme: str, viewport_label: str
) -> None:
    context = browser_instance.new_context(
        viewport=VIEWPORTS_BY_LABEL[viewport_label], color_scheme=colour_scheme, device_scale_factor=1)
    context.route("https://cdn.jsdelivr.net/**", lambda route_request: route_request.abort())
    page = context.new_page()
    console_error_texts: list[str] = []
    page_error_texts: list[str] = []
    def record_console_error(message) -> None:
        if message.type == "error" and not _is_ignored_console_error(message):
            console_error_texts.append(message.text)

    page.on("console", record_console_error)
    page.on("pageerror", lambda error: page_error_texts.append(str(error)))
    try:
        page.goto(observatory_route_url(observatory_url, route))
        page.locator("#page-root").wait_for(timeout=30_000)
        page.wait_for_function(
            "() => { const root = document.querySelector('#page-root');"
            " return root && root.textContent.trim().length > 0 && !root.textContent.includes('Loading'); }",
            timeout=30_000)
        page.screenshot(path=str(_screenshot_path(route, colour_scheme, viewport_label)), full_page=True)

        overflow_pixels = page.evaluate(
            "() => document.documentElement.scrollWidth - document.documentElement.clientWidth")
        assert overflow_pixels <= 1, f"{route} scrolls horizontally by {overflow_pixels} px at {viewport_label}"

        unlabelled_controls = page.evaluate(UNLABELLED_CONTROLS_SCRIPT)
        assert unlabelled_controls == [], f"{route}: controls without an accessible name: {unlabelled_controls}"

        assert console_error_texts == [], f"{route}: console errors: {console_error_texts}"
        assert page_error_texts == [], f"{route}: uncaught page errors: {page_error_texts}"
    finally:
        context.close()
