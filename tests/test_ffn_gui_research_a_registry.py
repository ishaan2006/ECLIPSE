from __future__ import annotations

import ast
import json
from pathlib import Path

from tools.ffn_observatory.gui.actions_research_a import ACTIONS
from tools.ffn_observatory.gui.registry import validate_action_definition

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]


def test_every_lane_d_cli_has_registered_action_with_all_declared_flags() -> None:
    coverage = json.loads((REPOSITORY_ROOT / "agent_state/ffn_gui/COVERAGE.json").read_text(encoding="utf-8"))
    lane_d_cli = [item for item in coverage["capabilities"] if item.get("lane") == "D" and item["kind"] == "cli_entry_point"]
    registered_ids = {capability_id for action in ACTIONS for capability_id in action.satisfies_capability_ids}
    assert {item["capability_id"] for item in lane_d_cli} <= registered_ids

    for action in ACTIONS:
        validate_action_definition(action)
        matching = [item for item in lane_d_cli if item["capability_id"] in action.satisfies_capability_ids]
        if not matching:
            continue
        capability = matching[0]
        registered_flags = {parameter.cli_flag for parameter in action.parameters if parameter.cli_flag}
        coverage_flags = {flag for parameter in capability["parameters"] for flag in parameter["flags"]}
        assert coverage_flags <= (registered_flags | set(action.intentionally_omitted_flags))


def test_research_page_renders_registered_tools_without_dynamic_html() -> None:
    source = (REPOSITORY_ROOT / "tools/ffn_observatory/viewer/pages/research.js").read_text(encoding="utf-8")
    assert "category === 'research'" in source
    assert "context.renderActionPanel" in source
    assert "textContent" in source
    assert "innerHTML" not in source


def test_actions_for_modules_using_split_access_declare_r52_guard() -> None:
    coverage = json.loads((REPOSITORY_ROOT / "agent_state/ffn_gui/COVERAGE.json").read_text(encoding="utf-8"))
    capability_by_id = {item["capability_id"]: item for item in coverage["capabilities"]}
    action_by_capability = {
        capability_id: action
        for action in ACTIONS
        for capability_id in action.satisfies_capability_ids
    }
    guarded_capabilities = [
        item for item in capability_by_id.values()
        if item.get("lane") == "D" and item["kind"] in {"cli_entry_point", "library_module"}
    ]
    for capability in guarded_capabilities:
        source_path = REPOSITORY_ROOT / capability["entry_point"]
        source = source_path.read_text(encoding="utf-8")
        tree = ast.parse(source)
        imports_split_access = any(
            isinstance(node, ast.ImportFrom)
            and node.module is not None
            and node.module.endswith("split_access")
            or isinstance(node, ast.Import)
            and any(alias.name.endswith("split_access") for alias in node.names)
            for node in ast.walk(tree)
        )
        references_split_guard = imports_split_access or "read_split_rows" in source
        if references_split_guard:
            action = action_by_capability.get(capability["capability_id"])
            assert action is not None, f"{capability['capability_id']} has split-access but no action"
            assert "R52" in action.guard_ids, f"{action.action_id} uses split-access but does not declare R52"
