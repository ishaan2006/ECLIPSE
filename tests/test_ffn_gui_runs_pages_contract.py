"""Contract tests for FFN Observatory run lifecycle pages and runners (Lane C2).

Tests the prompt tokenizer runner, router wiring for home/runs/prompt-lab, and page contracts.
"""

from __future__ import annotations

import json
import subprocess
import sys

from tests.ffn_gui_support import REPOSITORY_ROOT

TOKENIZER_MODEL = REPOSITORY_ROOT / "datasets/stage3_tok_v1/tok_v1.model"


def test_prompt_tokenizer_missing_tokenizer_exits_2():
    result = subprocess.run(
        [sys.executable, "-m", "tools.ffn_observatory.gui.runners.prompt_tokenizer",
         "--prompt", "hello", "--tokenizer", "nonexistent.model"],
        check=False,
        cwd=REPOSITORY_ROOT,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 2
    assert "Tokenizer not found: nonexistent.model" in result.stderr


def test_prompt_tokenizer_success_when_model_exists():
    if not TOKENIZER_MODEL.is_file():
        return
    result = subprocess.run(
        [sys.executable, "-m", "tools.ffn_observatory.gui.runners.prompt_tokenizer",
         "--prompt", "Can you compute 25 * 4?", "--tokenizer", str(TOKENIZER_MODEL)],
        check=False,
        cwd=REPOSITORY_ROOT,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0
    data = json.loads(result.stdout)
    assert data["prompt"] == "Can you compute 25 * 4?"
    assert isinstance(data["token_ids"], list)
    assert isinstance(data["pieces"], list)
    assert data["token_count"] == len(data["token_ids"])
    assert len(data["token_ids"]) > 0


def test_router_defines_c2_pages_with_valid_module_paths():
    router_source = (REPOSITORY_ROOT / "tools/ffn_observatory/viewer/router.js").read_text(encoding="utf-8")
    assert "{ routeName: 'home', title: 'Home', laneLabel: 'C', modulePath: './pages/home.js'" in router_source
    assert "{ routeName: 'runs', title: 'Runs', laneLabel: 'C', modulePath: './pages/runs.js'" in router_source
    assert "{ routeName: 'prompt-lab', title: 'Prompt Lab', laneLabel: 'C', modulePath: './pages/prompt_lab.js'" in router_source


def test_page_files_exist_and_export_mount_page():
    for filename in ("home.js", "runs.js", "prompt_lab.js"):
        path = REPOSITORY_ROOT / f"tools/ffn_observatory/viewer/pages/{filename}"
        assert path.is_file(), f"missing page file {filename}"
        content = path.read_text(encoding="utf-8")
        assert "export async function mountPage" in content, f"{filename} does not export mountPage"


def test_runs_page_contains_required_dom_hooks_and_actions():
    runs_source = (REPOSITORY_ROOT / "tools/ffn_observatory/viewer/pages/runs.js").read_text(encoding="utf-8")
    assert "data-run-picker" in runs_source
    assert "/api/server/switch-run" in runs_source
    assert "/api/comparisons/prompt" in runs_source
    assert "runs.fixture" in runs_source
    assert "runs.collect" in runs_source
    assert "runs.verify" in runs_source
    assert "runs.inspect" in runs_source
    assert "runs.compare" in runs_source
    assert "runs.export" in runs_source
    assert "runs.bundle_create" in runs_source
    assert "runs.bundle_validate" in runs_source
    assert "runs.bundle_unpack" in runs_source
    assert "neurons.csv" in runs_source
    assert "banks.csv" in runs_source


def test_prompt_lab_contains_observe_prompt_and_playback_switch():
    prompt_lab_source = (REPOSITORY_ROOT / "tools/ffn_observatory/viewer/pages/prompt_lab.js").read_text(encoding="utf-8")
    assert "runs.observe_prompt" in prompt_lab_source
    assert "/api/server/switch-run" in prompt_lab_source
    assert "#/explore" in prompt_lab_source
