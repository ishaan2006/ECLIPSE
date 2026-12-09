"""Lane coverage checker. Run from a lane worktree root:
  .venv/bin/python /Users/ishaandixit/orca/workspaces/TIG1/soldierfish/agent_state/ffn_gui/check_lane_coverage.py <LANE LETTER>
Reports: unknown capability ids, flag mismatches vs argparse, and lane capabilities not yet satisfied. Exit 1 if any.
Capabilities of kinds feature/troubleshooting/quickstart/viewer/http are reported separately (may be page surfaces)."""

from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path.cwd()))
COVERAGE = Path(__file__).resolve().parent / "COVERAGE.json"
MODULES = {"C": ["actions_runs"], "D": ["actions_research_a"], "E": ["actions_research_b"], "F": ["actions_setup"]}


def main(lane: str) -> int:
    coverage = {e["capability_id"]: e for e in json.loads(COVERAGE.read_text())["capabilities"]}
    actions = []
    for name in MODULES[lane]:
        module = importlib.import_module(f"tools.ffn_observatory.gui.{name}")
        actions += list(module.ACTIONS)
    from tools.ffn_observatory.gui.registry import validate_action_definition
    problems = 0
    satisfied: set[str] = set()
    for action in actions:
        validate_action_definition(action)
        flags = {p.cli_flag for p in action.parameters if p.cli_flag}
        for capability_id in action.satisfies_capability_ids:
            if capability_id not in coverage:
                print(f"UNKNOWN ID {action.action_id}: {capability_id}"); problems += 1; continue
            satisfied.add(capability_id)
            entry = coverage[capability_id]
            if entry["kind"] == "cli_entry_point" and entry.get("has_unresolved_parser_arguments"):
                print(f"INFO {action.action_id}: parser has helper-built arguments; confirm flags against --help yourself")
            elif entry["kind"] == "cli_entry_point":
                wanted = {f for p in entry["parameters"] for f in p["flags"]}
                flags = flags | set(action.intentionally_omitted_flags)
                if action.intentionally_omitted_flags:
                    print(f"OMITTED (needs auditor approval) {action.action_id}: {list(action.intentionally_omitted_flags)} reason={action.omission_reason}")
                if wanted - flags:
                    print(f"MISSING FLAGS {action.action_id} for {capability_id}: {sorted(wanted - flags)}"); problems += 1
                if flags - wanted:
                    print(f"EXTRA FLAGS {action.action_id} for {capability_id}: {sorted(flags - wanted)}"); problems += 1
    mine = [k for k, e in coverage.items() if e["lane"] == lane and not e.get("exclusion")]
    for kind in ("cli_entry_point", "library_module", "shell_script", "make_target", "quickstart_step", "troubleshooting_step", "viewer_control", "http_route"):
        missing = [k for k in mine if coverage[k]["kind"] == kind and k not in satisfied]
        if missing:
            print(f"UNSATISFIED {kind} ({len(missing)}): {missing}")
            problems += len(missing) if kind in ("cli_entry_point", "library_module") else 0
    print(f"actions={len(actions)} satisfied_capabilities={len(satisfied)} lane_capabilities={len(mine)} blocking_problems={problems}")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1]))
