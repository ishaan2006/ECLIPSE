REPOSITORY_ROOT := $(abspath $(CURDIR)/..)
VIRTUAL_ENVIRONMENT_BIN := $(REPOSITORY_ROOT)/.venv/bin

.PHONY: fast emulator browser viewer-check

# Host-only checks: lint, reference implementations, decoders. No emulator needed.
# Browser tests (marker "browser") are excluded: they need Chromium and take about 25 s (see browser below).
fast:
	$(VIRTUAL_ENVIRONMENT_BIN)/ruff check $(REPOSITORY_ROOT)
	cd $(REPOSITORY_ROOT) && $(VIRTUAL_ENVIRONMENT_BIN)/pytest -q -m "not emulator and not browser" reference tests || [ $$? -eq 5 ]

# Calculator programs run in headless CEmu (needs third_party/CEmu cemu-headless and a built program).
emulator:
	cd $(REPOSITORY_ROOT) && $(VIRTUAL_ENVIRONMENT_BIN)/pytest -q -m emulator tests

# F11 + GUI lane G: FFN Observatory viewer and GUI in headless Chromium (Playwright). One-time setup:
#   .venv/bin/pip install -r requirements-observatory.txt && .venv/bin/python -m playwright install chromium
browser:
	cd $(REPOSITORY_ROOT) && $(VIRTUAL_ENVIRONMENT_BIN)/pytest -q -m browser tests/test_ffn_observatory_browser.py tests/test_ffn_gui_browser_e2e.py tests/test_ffn_gui_visual.py

# F11: type-check the viewer's JavaScript (tsc --checkJs; pinned TypeScript in tools/ffn_observatory/viewer).
viewer-check:
	cd $(REPOSITORY_ROOT)/tools/ffn_observatory/viewer && (test -d node_modules || npm ci --no-audit --no-fund) && npx tsc -p tsconfig.json
