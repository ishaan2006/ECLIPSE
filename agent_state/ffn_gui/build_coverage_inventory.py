"""Regenerate agent_state/ffn_gui/COVERAGE.json by static discovery (AST + text scans, nothing is executed).

Run from the repository root:  python3 agent_state/ffn_gui/build_coverage_inventory.py

Phase 0 writes every entry with gui_surface=null and test_id=null. Later phases fill those two fields by editing
COVERAGE.json directly (the leader owns it). Re-running this script preserves any filled gui_surface, test_id,
exclusion and lane fields for capability ids that still exist, so it is safe to re-run after the code changes.
"""

from __future__ import annotations

import ast
import json
import re
import sys
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
COVERAGE_PATH = REPOSITORY_ROOT / "agent_state" / "ffn_gui" / "COVERAGE.json"
FEATURES_PATH = REPOSITORY_ROOT / "agent_state" / "ffn_observatory" / "FEATURES.json"
PRESERVED_FIELDS = ("gui_surface", "test_id", "exclusion", "lane")

# Lane routing for research CLIs, by module-name keyword. First match wins. Plan section 2: lane D = failure browser,
# classifiers, probes, patching, attention, copy tools, decode modes, integer parity, calibration; lane E = the rest.
LANE_D_KEYWORDS = (
    "failure", "classif", "probe", "patch", "attention", "copy", "decode", "integer", "parity", "calibration",
    "directions", "steering", "knockout", "component", "token_weight", "soft_decay", "rollout", "router",
    "taxonomy", "explain", "error", "ambiguity", "constraint", "constrained", "allowed_set", "replay", "oracle",
    "split_leak", "leak", "emulator", "constant_miner", "d1_", "branch", "statistics", "class_migration",
)
CORE_LANE_C_MODULES = {
    "tools/ffn_observatory/__main__.py", "tools/ffn_observatory/quickstart_fixture.py",
    "tools/ffn_observatory/prepare_stage3_chat_input.py", "tools/observe_prompt.py",
    "tools/ffn_observatory/measure_resources.py", "tools/ffn_observatory/validate_trained_checkpoint.py",
}


def literal_or_source(node: ast.AST) -> object:
    try:
        return ast.literal_eval(node)
    except (ValueError, SyntaxError):
        return {"source": ast.unparse(node)}


def describe_add_argument(call: ast.Call) -> dict:
    names = [argument.value for argument in call.args if isinstance(argument, ast.Constant) and isinstance(argument.value, str)]
    keywords = {keyword.arg: keyword.value for keyword in call.keywords if keyword.arg}
    flag_names = [name for name in names if name.startswith("-")]
    positional_name = next((name for name in names if not name.startswith("-")), None)
    action = literal_or_source(keywords["action"]) if "action" in keywords else None
    type_node = keywords.get("type")
    return {
        "parameter_name": flag_names[0].lstrip("-").replace("-", "_") if flag_names else positional_name,
        "flags": flag_names,
        "is_positional": not flag_names,
        "value_type": ast.unparse(type_node) if type_node is not None else ("bool_flag" if action in ("store_true", "store_false") else "str"),
        "required": bool(literal_or_source(keywords["required"])) if "required" in keywords else (not flag_names and keywords.get("nargs") is None),
        "default": literal_or_source(keywords["default"]) if "default" in keywords else None,
        "choices": literal_or_source(keywords["choices"]) if "choices" in keywords else None,
        "action": action,
        "nargs": literal_or_source(keywords["nargs"]) if "nargs" in keywords else None,
        "help": literal_or_source(keywords["help"]) if "help" in keywords else None,
        "is_path": bool(type_node is not None and "Path" in ast.unparse(type_node)),
    }


def walk_without_entering_nested_functions(statements: list[ast.stmt]) -> list[ast.AST]:
    collected: list[ast.AST] = []
    pending: list[ast.AST] = [node for node in statements if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda))]
    while pending:
        node = pending.pop(0)
        collected.append(node)
        for child in ast.iter_child_nodes(node):
            if not isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
                pending.append(child)
    return collected


def extract_parsers(source_text: str) -> dict[str, list[dict]]:
    """Return {subcommand_path ('' for root, 'bundle create' for nested): [parameter, ...]}. Scope = one function body."""
    tree = ast.parse(source_text)
    scopes: list[list[ast.stmt]] = [tree.body]
    scopes += [node.body for node in ast.walk(tree) if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))]
    discovered: dict[str, list[dict]] = {}
    for scope_body in scopes:
        parser_path_by_variable: dict[str, str] = {}
        subparsers_parent_by_variable: dict[str, str] = {}
        statements = list(walk_without_entering_nested_functions(scope_body))
        for node in statements:
            if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name) and isinstance(node.value, ast.Call):
                target = node.targets[0].id
                call = node.value
                function = call.func
                function_text = ast.unparse(function)
                if function_text.endswith("ArgumentParser"):
                    parser_path_by_variable[target] = ""
                elif isinstance(function, ast.Attribute) and function.attr == "add_subparsers" and isinstance(function.value, ast.Name):
                    subparsers_parent_by_variable[target] = parser_path_by_variable.get(function.value.id, "")
                elif isinstance(function, ast.Attribute) and function.attr == "add_parser" and isinstance(function.value, ast.Name):
                    parent = subparsers_parent_by_variable.get(function.value.id, "")
                    name = call.args[0].value if call.args and isinstance(call.args[0], ast.Constant) else "?"
                    parser_path_by_variable[target] = f"{parent} {name}".strip()
                    discovered.setdefault(parser_path_by_variable[target], [])
        for node in statements:
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "add_argument":
                owner = node.func.value
                if isinstance(owner, ast.Name) and owner.id in parser_path_by_variable:
                    path = parser_path_by_variable[owner.id]
                elif isinstance(owner, ast.Name):
                    path = "(unresolved)"
                else:
                    continue
                discovered.setdefault(path, []).append(describe_add_argument(node))
    return discovered


def classify_side_effects(parameters: list[dict], argv_text: str) -> str:
    names = {parameter["parameter_name"] for parameter in parameters}
    flag_text = " ".join(sorted(str(name) for name in names))
    if any(word in flag_text for word in ("delete", "remove", "prune", "clean", "force", "overwrite")):
        return "destructive"
    if names & {"output", "output_directory", "out", "out_dir", "output_dir", "destination", "output_path", "output_root", "write"}:
        return "writes_build_dir"
    if any(word in argv_text for word in ("train", "collect", "dream", "sweep", "run")):
        return "long_compute"
    return "read_only"


def choose_lane(module_path: str) -> str:
    if module_path in CORE_LANE_C_MODULES:
        return "C"
    lowered = Path(module_path).stem.lower()
    return "D" if any(keyword in lowered for keyword in LANE_D_KEYWORDS) else "E"


def public_function_names(source_text: str) -> list[str]:
    return [node.name for node in ast.parse(source_text).body if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and not node.name.startswith("_")]


def discover_cli_entries() -> list[dict]:
    entries: list[dict] = []
    for module_file in sorted((REPOSITORY_ROOT / "tools").rglob("*.py")):
        if "node_modules" in module_file.parts:
            continue
        source_text = module_file.read_text(encoding="utf-8", errors="replace")
        has_entry_guard = "__name__" in source_text and "__main__" in source_text
        if not has_entry_guard and "argparse" not in source_text:
            continue
        relative_path = module_file.relative_to(REPOSITORY_ROOT).as_posix()
        module_name = relative_path[:-3].replace("/", ".")
        if module_file.name == "__main__.py":
            module_name = module_name[: -len(".__main__")]
        parsers = extract_parsers(source_text)
        if not parsers and not has_entry_guard:
            continue
        is_runnable_as_module = has_entry_guard or module_file.name == "__main__.py"
        subcommand_paths = [path for path in parsers if path not in ("", "(unresolved)")]
        leaf_paths = [path for path in subcommand_paths if not any(other.startswith(path + " ") for other in subcommand_paths)]
        targets = leaf_paths if leaf_paths else [""]
        for path in targets:
            parameters = list(parsers.get("", [])) + list(parsers.get("(unresolved)", []))
            parents = path.split(" ")
            for depth in range(1, len(parents)):
                parameters += parsers.get(" ".join(parents[:depth]), [])
            if path:
                parameters += parsers.get(path, [])
            identifier_suffix = f"{module_name}" + (f":{path.replace(' ', '.')}" if path else "")
            argv = ["python", "-m", module_name] + (path.split(" ") if path else [])
            entries.append({
                "capability_id": f"cli:{identifier_suffix}",
                "kind": "cli_entry_point",
                "entry_point": relative_path,
                "argv_shape": argv,
                "runnable_as_module": is_runnable_as_module,
                "parameters": parameters,
                "has_unresolved_parser_arguments": "(unresolved)" in parsers,
                "inputs_read": "see parameters with is_path=true and help text",
                "outputs_written": "see parameters named output/destination/out_dir",
                "runtime_class": "unclassified",
                "side_effect_class": classify_side_effects(parameters, identifier_suffix),
                "existing_guard": None,
                "lane": choose_lane(relative_path),
            })
    return entries


def discover_shell_scripts() -> list[dict]:
    script_paths = sorted(list(REPOSITORY_ROOT.glob("*.sh")) + list((REPOSITORY_ROOT / "tools").glob("*.sh")))
    entries = []
    for script_path in script_paths:
        relative_path = script_path.relative_to(REPOSITORY_ROOT).as_posix()
        entries.append({
            "capability_id": f"script:{relative_path}",
            "kind": "shell_script",
            "entry_point": relative_path,
            "argv_shape": ["bash", relative_path],
            "parameters": [],
            "runtime_class": "unclassified",
            "side_effect_class": "unclassified",
            "existing_guard": None,
            "lane": "F" if script_path.name == "observatory.sh" else "C",
        })
    return entries


def discover_make_targets() -> list[dict]:
    makefile_text = (REPOSITORY_ROOT / "tests" / "Makefile").read_text(encoding="utf-8")
    targets = re.findall(r"^([A-Za-z][A-Za-z0-9_-]*):", makefile_text, flags=re.MULTILINE)
    return [{
        "capability_id": f"make:{target}", "kind": "make_target", "entry_point": "tests/Makefile",
        "argv_shape": ["make", "-C", "tests", target], "parameters": [], "runtime_class": "minutes",
        "side_effect_class": "long_compute" if target != "fast" else "writes_build_dir",
        "existing_guard": None, "lane": "F",
    } for target in targets]


def discover_quickstart_steps() -> list[dict]:
    text = (REPOSITORY_ROOT / "docs" / "ffn_observatory" / "QUICKSTART.md").read_text(encoding="utf-8")
    entries = []
    for heading, block in re.findall(r"^### ([A-Z]\d+\. [^\n]+)\n```sh quickstart-offline\n(.*?)```", text, flags=re.MULTILINE | re.DOTALL):
        step_id = heading.split(".")[0]
        entries.append({
            "capability_id": f"quickstart:{step_id}", "kind": "quickstart_step", "entry_point": "docs/ffn_observatory/QUICKSTART.md",
            "title": heading, "argv_shape": ["(shell block in docs)"], "parameters": [], "runtime_class": "unclassified",
            "side_effect_class": "writes_build_dir", "existing_guard": None, "lane": "C",
        })
    sections = re.findall(r"^## (\d+\. [^\n]+)$", (REPOSITORY_ROOT / "docs" / "ffn_observatory" / "TROUBLESHOOTING.md").read_text(encoding="utf-8"), flags=re.MULTILINE)
    for section in sections:
        entries.append({
            "capability_id": f"troubleshooting:{section.split('.')[0].zfill(2)}", "kind": "troubleshooting_step",
            "entry_point": "docs/ffn_observatory/TROUBLESHOOTING.md", "title": section, "argv_shape": ["(doc remedy)"],
            "parameters": [], "runtime_class": "unclassified", "side_effect_class": "unclassified", "existing_guard": None, "lane": "F",
        })
    return entries


def discover_viewer_controls() -> list[dict]:
    html_text = (REPOSITORY_ROOT / "tools/ffn_observatory/viewer/index.html").read_text(encoding="utf-8")
    entries = []
    for element_id in dict.fromkeys(re.findall(r'<(?:button|select|input|a|label|details|summary)\b[^>]*\bid="([^"]+)"', html_text)):
        entries.append({
            "capability_id": f"viewer:{element_id}", "kind": "viewer_control", "entry_point": "tools/ffn_observatory/viewer/index.html",
            "argv_shape": [], "parameters": [], "runtime_class": "instant", "side_effect_class": "read_only",
            "existing_guard": None, "lane": "B",
        })
    return entries


def discover_http_routes() -> list[dict]:
    routes = {
        "GET /api/health": "B", "GET /api/runs": "B", "GET /api/runs/<run_id>": "B",
        "GET /api/runs/<run_id>/banks/<bank>": "B", "GET /api/runs/<run_id>/samples": "B",
        "GET /api/runs/<run_id>/samples/<sample_id>/frames": "B", "GET /api/runs/<run_id>/pipeline": "B",
        "GET /api/runs/<run_id>/export/{neurons,banks}.{csv,json}": "B", "GET /api/comparisons/prompt": "C",
    }
    app_text = (REPOSITORY_ROOT / "tools/ffn_observatory/server/app.py").read_text(encoding="utf-8")
    missing = [route for route in routes if route.split(" ")[1].split("/")[-1].isalpha() and route.split("/")[-1] not in app_text and "<" not in route]
    if missing:
        raise RuntimeError(f"inventory route list is stale; app.py no longer mentions {missing}")
    return [{
        "capability_id": f"http:{route}", "kind": "http_route", "entry_point": "tools/ffn_observatory/server/app.py",
        "argv_shape": [], "parameters": [], "runtime_class": "instant", "side_effect_class": "read_only",
        "existing_guard": "R52 split-access guard on /api/runs/<id>/* (X-Principal, X-Candidate-Id, X-Split-Hash headers)" if "runs/<run_id>" in route else None,
        "lane": lane,
    } for route, lane in routes.items()]


def discover_library_modules(cli_entry_points: set[str]) -> list[dict]:
    entries = []
    for module_file in sorted((REPOSITORY_ROOT / "tools" / "ffn_observatory").rglob("*.py")):
        relative_path = module_file.relative_to(REPOSITORY_ROOT).as_posix()
        if relative_path in cli_entry_points or module_file.name == "__init__.py" or "/viewer/" in relative_path:
            continue
        source_text = module_file.read_text(encoding="utf-8", errors="replace")
        functions = public_function_names(source_text)
        if not functions:
            continue
        entries.append({
            "capability_id": f"library:{relative_path[:-3].replace('/', '.')}", "kind": "library_module",
            "entry_point": relative_path, "argv_shape": ["(runner script required: tools/ffn_observatory/gui/runners/)"],
            "public_functions": functions, "parameters": [], "runtime_class": "unclassified",
            "side_effect_class": "unclassified", "existing_guard": None, "lane": choose_lane(relative_path),
        })
    return entries


def discover_feature_entries(all_entries: list[dict]) -> list[dict]:
    features = json.loads(FEATURES_PATH.read_text(encoding="utf-8"))["features"]
    capability_ids_by_file: dict[str, list[str]] = {}
    for entry in all_entries:
        capability_ids_by_file.setdefault(entry["entry_point"], []).append(entry["capability_id"])
    feature_entries = []
    for feature in features:
        implementation_files = feature["implementation_files"]
        linked = sorted({capability for path in implementation_files for capability in capability_ids_by_file.get(path, [])})
        has_cli = any(c.startswith(("cli:", "script:")) for c in linked)
        touches_viewer = any("/viewer/" in path for path in implementation_files)
        touches_server = any(path.endswith("server/app.py") for path in implementation_files)
        if has_cli:
            invocation = "cli"
        elif touches_viewer:
            invocation = "viewer_control"
        elif touches_server:
            invocation = "http_api"
        elif linked:
            invocation = "python_library_only"
        else:
            invocation = "automatic_or_internal"
        feature_entries.append({
            "capability_id": f"feature:{feature['id']}", "kind": "feature", "feature_id": feature["id"], "title": feature["title"],
            "implementation_files": implementation_files, "linked_capability_ids": linked, "invocation_today": invocation,
            "argv_shape": [], "parameters": [], "runtime_class": "unclassified", "side_effect_class": "unclassified",
            "existing_guard": next((word for word in ("R52", "O46", "O47", "O48") if word in json.dumps(feature)), None),
            "lane": "G-coverage-closer", "entry_point": implementation_files[0] if implementation_files else "",
        })
    return feature_entries


def main() -> int:
    cli_entries = discover_cli_entries()
    cli_entry_points = {entry["entry_point"] for entry in cli_entries}
    non_feature = (cli_entries + discover_shell_scripts() + discover_make_targets() + discover_quickstart_steps()
                   + discover_viewer_controls() + discover_http_routes() + discover_library_modules(cli_entry_points))
    entries = non_feature + discover_feature_entries(non_feature)
    previous = {}
    if COVERAGE_PATH.exists():
        previous = {entry["capability_id"]: entry for entry in json.loads(COVERAGE_PATH.read_text(encoding="utf-8"))["capabilities"]}
    seen: set[str] = set()
    for entry in entries:
        if entry["capability_id"] in seen:
            raise RuntimeError(f"duplicate capability_id {entry['capability_id']}")
        seen.add(entry["capability_id"])
        old = previous.get(entry["capability_id"], {})
        for field in PRESERVED_FIELDS:
            entry[field] = old.get(field, entry.get(field))
        entry.setdefault("gui_surface", None)
        entry.setdefault("test_id", None)
        entry.setdefault("exclusion", None)
    document = {"schema": "ffn_gui_coverage_v1", "capability_count": len(entries), "capabilities": entries}
    COVERAGE_PATH.write_text(json.dumps(document, indent=1, sort_keys=False) + "\n", encoding="utf-8")
    counts: dict[str, int] = {}
    for entry in entries:
        counts[entry["kind"]] = counts.get(entry["kind"], 0) + 1
    print(f"wrote {COVERAGE_PATH.relative_to(REPOSITORY_ROOT)} capabilities={len(entries)} by_kind={counts}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
