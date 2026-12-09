"""Shared helpers for the FFN Observatory GUI test lane (lane G).

Three groups of helpers live here:

1. Surface discovery (static; nothing is executed except importing a module's ``build_parser`` when it has one):
   CLI flags and subcommands, library modules, shell scripts, Makefile targets, viewer control ids, quickstart steps
   and FEATURES.json ids. The parity test in ``test_ffn_gui_parity.py`` compares these with COVERAGE.json and with the
   action registry, and reports every gap by name.
2. Gap computation: pure functions over plain data, so the parity test can prove that it fails on synthetic input.
3. A raw-HTTP client and a server launcher for the security and browser tests. Real-server tests call
   ``gui_backend_skip_reason()`` / ``observatory_launcher_skip_reason()`` and skip with that explicit reason when the
   GUI backend (lane A) or the launcher (lane F) is not in the tree yet.
"""

from __future__ import annotations

import argparse
import ast
import http.client
import importlib
import importlib.util
import inspect
import json
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import time
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

REPOSITORY_ROOT = Path(__file__).resolve().parent.parent
COVERAGE_PATH = REPOSITORY_ROOT / "agent_state" / "ffn_gui" / "COVERAGE.json"
FEATURES_PATH = REPOSITORY_ROOT / "agent_state" / "ffn_observatory" / "FEATURES.json"
VIEWER_INDEX_PATH = REPOSITORY_ROOT / "tools" / "ffn_observatory" / "viewer" / "index.html"
QUICKSTART_PATH = REPOSITORY_ROOT / "docs" / "ffn_observatory" / "QUICKSTART.md"
MAKEFILE_PATH = REPOSITORY_ROOT / "tests" / "Makefile"
OBSERVATORY_LAUNCHER_PATH = REPOSITORY_ROOT / "observatory.sh"
PARITY_ENFORCE_ENVIRONMENT_VARIABLE = "FFN_GUI_PARITY_ENFORCE"
SKIPPED_DIRECTORY_NAMES = frozenset({".venv", "third_party", "build", "node_modules", "__pycache__", "datasets"})
ERROR_ENVELOPE_KEYS = ("error", "parameter", "code")


# --------------------------------------------------------------------------------------------------------------------
# 1. Surface discovery
# --------------------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class CliFlagSurface:
    """One option of one CLI (sub)command, as an argparse parser declares it."""

    capability_id: str                 # "cli:tools.ffn_observatory:bundle.create" or "cli:tools.x" without subcommand
    module_name: str                   # dotted module, e.g. "tools.ffn_observatory"
    subcommand_path: tuple[str, ...]   # ("bundle", "create") or ()
    flag: str                          # "--output"
    discovered_by: str                 # "build_parser" (imported parser) or "ast" (static fallback)


@dataclass
class DiscoveredSurfaces:
    cli_flags: list[CliFlagSurface] = field(default_factory=list)
    cli_capability_ids: set[str] = field(default_factory=set)
    library_capability_ids: set[str] = field(default_factory=set)
    script_capability_ids: set[str] = field(default_factory=set)
    make_capability_ids: set[str] = field(default_factory=set)
    viewer_capability_ids: set[str] = field(default_factory=set)
    quickstart_capability_ids: set[str] = field(default_factory=set)
    feature_capability_ids: set[str] = field(default_factory=set)

    def all_capability_ids(self) -> set[str]:
        return (
            self.cli_capability_ids | self.library_capability_ids | self.script_capability_ids
            | self.make_capability_ids | self.viewer_capability_ids | self.quickstart_capability_ids
            | self.feature_capability_ids
        )


def module_name_for_python_file(python_file: Path, repository_root: Path) -> str:
    """Dotted module name; ``pkg/__main__.py`` and ``pkg/__init__.py`` name the package ``pkg``."""
    relative_path = python_file.resolve().relative_to(repository_root.resolve())
    parts = list(relative_path.with_suffix("").parts)
    if parts[-1] in ("__main__", "__init__"):
        parts = parts[:-1]
    return ".".join(parts)


def _python_files_under(directory: Path) -> list[Path]:
    if not directory.is_dir():
        return []
    return sorted(
        path for path in directory.rglob("*.py")
        if not any(part in SKIPPED_DIRECTORY_NAMES for part in path.parts)
    )


def _walk_parser_flags(
    parser: argparse.ArgumentParser, subcommand_path: tuple[str, ...]
) -> Iterable[tuple[tuple[str, ...], str]]:
    """Yield (subcommand_path, flag) for every long option, recursing into subparsers."""
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            for choice_name, sub_parser in action.choices.items():
                yield from _walk_parser_flags(sub_parser, subcommand_path + (choice_name,))
            continue
        for option_string in action.option_strings:
            if option_string.startswith("--") and option_string != "--help":
                yield subcommand_path, option_string


def _walk_parser_subcommand_paths(
    parser: argparse.ArgumentParser, subcommand_path: tuple[str, ...]
) -> Iterable[tuple[str, ...]]:
    yielded_any_subcommand = False
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            for choice_name, sub_parser in action.choices.items():
                yielded_any_subcommand = True
                yield from _walk_parser_subcommand_paths(sub_parser, subcommand_path + (choice_name,))
    if not yielded_any_subcommand and subcommand_path:
        yield subcommand_path


def _cli_capability_id(module_name: str, subcommand_path: tuple[str, ...]) -> str:
    if not subcommand_path:
        return f"cli:{module_name}"
    return f"cli:{module_name}:{'.'.join(subcommand_path)}"


def _ast_flags_and_subcommands(python_file: Path) -> tuple[set[str], set[str]]:
    """Static fallback for parsers that are built by helpers that cannot be called safely."""
    syntax_tree = ast.parse(python_file.read_text(encoding="utf-8"), filename=str(python_file))
    flags: set[str] = set()
    subcommands: set[str] = set()
    for node in ast.walk(syntax_tree):
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
            continue
        if not node.args or not isinstance(node.args[0], ast.Constant) or not isinstance(node.args[0].value, str):
            continue
        literal = node.args[0].value
        if node.func.attr == "add_argument" and literal.startswith("--"):
            flags.add(literal)
        if node.func.attr == "add_parser":
            subcommands.add(literal)
    return flags, subcommands


def discover_cli_surfaces(repository_root: Path = REPOSITORY_ROOT) -> list[CliFlagSurface]:
    """Find every argparse CLI under tools/ and list its subcommands and long flags.

    A module with a ``build_parser()`` function is imported and its parser is walked (exact subcommands and flags).
    Any other module that builds an ArgumentParser is read with the AST (flags only, no subcommand attribution).
    Failing to import a module with ``build_parser`` raises: a silent skip would hide CLI surface from the parity test.
    """
    repository_text_root = repository_root.resolve()
    discovered: list[CliFlagSurface] = []
    for python_file in _python_files_under(repository_text_root / "tools"):
        source_text = python_file.read_text(encoding="utf-8")
        if "ArgumentParser(" not in source_text:
            continue
        module_name = module_name_for_python_file(python_file, repository_text_root)
        if "def build_parser" in source_text:
            importable_name = ".".join(python_file.resolve().relative_to(repository_text_root).with_suffix("").parts)
            try:
                module = importlib.import_module(importable_name)
            except Exception as error:
                raise RuntimeError(f"cannot import {importable_name} to read its build_parser(): {error!r}") from error
            parser = module.build_parser()
            if not isinstance(parser, argparse.ArgumentParser):
                raise RuntimeError(f"{module_name}.build_parser() did not return an ArgumentParser")
            for subcommand_path, flag in _walk_parser_flags(parser, ()):
                discovered.append(CliFlagSurface(
                    capability_id=_cli_capability_id(module_name, subcommand_path),
                    module_name=module_name, subcommand_path=subcommand_path, flag=flag, discovered_by="build_parser",
                ))
            for subcommand_path in _walk_parser_subcommand_paths(parser, ()):
                if not any(item.subcommand_path == subcommand_path for item in discovered):
                    discovered.append(CliFlagSurface(
                        capability_id=_cli_capability_id(module_name, subcommand_path),
                        module_name=module_name, subcommand_path=subcommand_path, flag="", discovered_by="build_parser",
                    ))
        else:
            flags, subcommands = _ast_flags_and_subcommands(python_file)
            for flag in sorted(flags):
                discovered.append(CliFlagSurface(
                    capability_id=_cli_capability_id(module_name, ()), module_name=module_name,
                    subcommand_path=(), flag=flag, discovered_by="ast",
                ))
            for subcommand_name in sorted(subcommands):
                discovered.append(CliFlagSurface(
                    capability_id=_cli_capability_id(module_name, (subcommand_name,)), module_name=module_name,
                    subcommand_path=(subcommand_name,), flag="", discovered_by="ast",
                ))
    return discovered


def discover_library_capability_ids(repository_root: Path = REPOSITORY_ROOT) -> set[str]:
    """Modules under tools/ffn_observatory that define at least one public top-level function (lane modules excluded)."""
    library_ids: set[str] = set()
    package_root = repository_root / "tools" / "ffn_observatory"
    for python_file in _python_files_under(package_root):
        relative_parts = python_file.relative_to(package_root).parts
        if relative_parts[0] in ("gui", "viewer") or python_file.name in ("__main__.py", "__init__.py"):
            continue
        syntax_tree = ast.parse(python_file.read_text(encoding="utf-8"), filename=str(python_file))
        has_public_function = any(
            isinstance(node, ast.FunctionDef) and not node.name.startswith("_") for node in syntax_tree.body
        )
        if has_public_function:
            library_ids.add(f"library:{module_name_for_python_file(python_file, repository_root)}")
    return library_ids


def discover_script_capability_ids(repository_root: Path = REPOSITORY_ROOT) -> set[str]:
    """Shell scripts at the repository root and under tools/ (repository-relative path)."""
    script_paths = list(repository_root.glob("*.sh"))
    tools_directory = repository_root / "tools"
    if tools_directory.is_dir():
        script_paths += [
            path for path in tools_directory.rglob("*.sh")
            if not any(part in SKIPPED_DIRECTORY_NAMES for part in path.parts)
        ]
    return {f"script:{path.resolve().relative_to(repository_root.resolve()).as_posix()}" for path in script_paths}


def discover_make_capability_ids(makefile_path: Path = MAKEFILE_PATH) -> set[str]:
    """Targets of tests/Makefile. A target line is ``name:`` at column 0, not a ``NAME := value`` assignment."""
    target_pattern = re.compile(r"^([A-Za-z][A-Za-z0-9_-]*)\s*:(?!=)")
    target_names: set[str] = set()
    for line in makefile_path.read_text(encoding="utf-8").splitlines():
        match = target_pattern.match(line)
        if match:
            target_names.add(match.group(1))
    return {f"make:{name}" for name in target_names}


class _ViewerControlIdCollector(HTMLParser):
    INTERACTIVE_TAGS = frozenset({"button", "select", "input", "textarea", "a"})

    def __init__(self) -> None:
        super().__init__()
        self.control_ids: set[str] = set()

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag not in self.INTERACTIVE_TAGS:
            return
        for attribute_name, attribute_value in attrs:
            if attribute_name == "id" and attribute_value:
                self.control_ids.add(attribute_value)


def discover_viewer_capability_ids(index_path: Path = VIEWER_INDEX_PATH) -> set[str]:
    collector = _ViewerControlIdCollector()
    collector.feed(index_path.read_text(encoding="utf-8"))
    return {f"viewer:{control_id}" for control_id in collector.control_ids}


_QUICKSTART_HEADING_PATTERN = re.compile(r"^###\s+([A-Z]\d+)\.")


def discover_quickstart_capability_ids(quickstart_path: Path = QUICKSTART_PATH) -> set[str]:
    """Step ids (``A1``, ``B2``...) of every heading whose fenced block is marked ``sh quickstart-offline``."""
    step_ids: set[str] = set()
    current_step_id: str | None = None
    for line in quickstart_path.read_text(encoding="utf-8").splitlines():
        heading_match = _QUICKSTART_HEADING_PATTERN.match(line)
        if heading_match:
            current_step_id = heading_match.group(1)
            continue
        if line.startswith("```sh quickstart-offline") and current_step_id is not None:
            step_ids.add(f"quickstart:{current_step_id}")
    return step_ids


def discover_feature_capability_ids(features_path: Path = FEATURES_PATH) -> set[str]:
    document = json.loads(features_path.read_text(encoding="utf-8"))
    return {f"feature:{feature['id']}" for feature in document["features"]}


def discover_all_surfaces(repository_root: Path = REPOSITORY_ROOT) -> DiscoveredSurfaces:
    cli_surfaces = discover_cli_surfaces(repository_root)
    return DiscoveredSurfaces(
        cli_flags=cli_surfaces,
        cli_capability_ids={surface.capability_id for surface in cli_surfaces},
        library_capability_ids=discover_library_capability_ids(repository_root),
        script_capability_ids=discover_script_capability_ids(repository_root),
        make_capability_ids=discover_make_capability_ids(repository_root / "tests" / "Makefile"),
        viewer_capability_ids=discover_viewer_capability_ids(
            repository_root / "tools" / "ffn_observatory" / "viewer" / "index.html"),
        quickstart_capability_ids=discover_quickstart_capability_ids(
            repository_root / "docs" / "ffn_observatory" / "QUICKSTART.md"),
        feature_capability_ids=discover_feature_capability_ids(repository_root / "agent_state" / "ffn_observatory" / "FEATURES.json"),
    )


def load_coverage_capabilities(coverage_path: Path = COVERAGE_PATH) -> list[dict[str, Any]]:
    return json.loads(coverage_path.read_text(encoding="utf-8"))["capabilities"]


class RegistryNotMergedError(RuntimeError):
    """Raised when lane A's registry loader is absent; the parity test reports it as the first gap."""


def load_registered_actions() -> dict[str, Any]:
    """Return {action_id: ActionDefinition} from the lane A loader. Missing loader raises RegistryNotMergedError."""
    if importlib.util.find_spec("tools.ffn_observatory.gui.registry_loader") is None:
        raise RegistryNotMergedError(
            "tools/ffn_observatory/gui/registry_loader.py does not exist: lane A (backend) is not merged")
    loader_module = importlib.import_module("tools.ffn_observatory.gui.registry_loader")
    return dict(loader_module.load_all_actions())


# --------------------------------------------------------------------------------------------------------------------
# 2. Gap computation (pure; the synthetic proofs call these directly)
# --------------------------------------------------------------------------------------------------------------------


def _action_covers_capability(action: Any, capability_id: str) -> bool:
    return capability_id in action.satisfies_capability_ids


def _test_node_resolves(test_id: str | None) -> bool:
    """``tests/x.py`` names a file; ``tests/x.py::name`` or ``tests/x.py::Class::name`` names a def/class in it."""
    if not test_id:
        return False
    file_part, _, node_path = test_id.partition("::")
    test_file = REPOSITORY_ROOT / file_part
    if not test_file.is_file():
        return False
    if not node_path:
        return True
    syntax_tree = ast.parse(test_file.read_text(encoding="utf-8"), filename=str(test_file))
    scope_nodes: list[ast.AST] = list(syntax_tree.body)
    for name_part in node_path.split("::"):
        matching = [node for node in scope_nodes
                    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node.name == name_part]
        if not matching:
            return False
        scope_nodes = list(matching[0].body) if isinstance(matching[0], ast.ClassDef) else []
    return True


def find_parity_gaps(
    *,
    discovered: DiscoveredSurfaces,
    actions: Mapping[str, Any],
    coverage_capabilities: Sequence[Mapping[str, Any]],
    test_node_resolves: Any = _test_node_resolves,
) -> list[str]:
    """Return one human-readable line per gap. An empty list means the parity rules hold.

    Rules (ECLIPSE plan section 6, test (g)):
    - every discovered CLI subcommand is satisfied by some action;
    - every discovered CLI flag has an action parameter with the same ``cli_flag`` on an action that satisfies that
      subcommand (or, for a module without subcommands, that module's capability);
    - every discovered library, FEATURES, script and make id is satisfied by some action;
    - every discovered viewer/quickstart id is present in COVERAGE;
    - every COVERAGE entry has either a non-null gui_surface or an exclusion that names the auditor, and a test_id
      that resolves to a real test file (and test node when given);
    - every action only refers to COVERAGE capability ids that exist.
    """
    gaps: list[str] = []
    coverage_by_capability_id = {entry["capability_id"]: entry for entry in coverage_capabilities}
    all_satisfied_ids = {capability for action in actions.values() for capability in action.satisfies_capability_ids}

    for action_id, action in sorted(actions.items()):
        for capability_id in action.satisfies_capability_ids:
            if capability_id not in coverage_by_capability_id:
                gaps.append(f"action {action_id} refers to unknown capability {capability_id}")

    for capability_id in sorted(discovered.cli_capability_ids):
        if capability_id not in coverage_by_capability_id:
            gaps.append(f"{capability_id} is discovered in the code but missing from COVERAGE.json "
                        f"(rerun agent_state/ffn_gui/build_coverage_inventory.py)")
        if capability_id not in all_satisfied_ids:
            gaps.append(f"{capability_id} has no action (no action lists it in satisfies_capability_ids)")

    for surface in discovered.cli_flags:
        if not surface.flag:
            continue
        covering_actions = [action for action in actions.values()
                            if _action_covers_capability(action, surface.capability_id)]
        covering_flags = {parameter.cli_flag for action in covering_actions for parameter in action.parameters}
        if surface.flag not in covering_flags:
            gaps.append(f"{surface.capability_id}: flag {surface.flag} has no action parameter with "
                        f"cli_flag {surface.flag!r} (discovered by {surface.discovered_by})")

    for discovered_group, label in (
        (discovered.library_capability_ids, "library module"),
        (discovered.feature_capability_ids, "FEATURES.json feature"),
        (discovered.script_capability_ids, "shell script"),
        (discovered.make_capability_ids, "Makefile target"),
    ):
        for capability_id in sorted(discovered_group):
            if capability_id not in coverage_by_capability_id:
                gaps.append(f"{label} {capability_id} is missing from COVERAGE.json "
                            f"(rerun agent_state/ffn_gui/build_coverage_inventory.py)")
            if capability_id not in all_satisfied_ids:
                gaps.append(f"{label} {capability_id} has no action (satisfies_capability_ids)")

    for capability_id in sorted(discovered.viewer_capability_ids | discovered.quickstart_capability_ids):
        if capability_id not in coverage_by_capability_id:
            gaps.append(f"{capability_id} is discovered in the code/docs but missing from COVERAGE.json")

    for entry in coverage_capabilities:
        capability_id = entry["capability_id"]
        exclusion_text = entry.get("exclusion")
        exclusion_names_auditor = isinstance(exclusion_text, str) and "auditor" in exclusion_text.lower()
        if entry.get("gui_surface") is None and not exclusion_names_auditor:
            gaps.append(f"{capability_id}: gui_surface is null and there is no exclusion approved by the auditor")
        if not test_node_resolves(entry.get("test_id")):
            gaps.append(f"{capability_id}: test_id {entry.get('test_id')!r} does not resolve to a real test")
    return gaps


def describe_gaps_for_failure_message(gaps: Sequence[str], maximum_lines: int = 40) -> str:
    shown = list(gaps[:maximum_lines])
    hidden_count = len(gaps) - len(shown)
    lines = [f"{len(gaps)} parity gap(s):"] + [f"  - {gap}" for gap in shown]
    if hidden_count:
        lines.append(f"  ... and {hidden_count} more")
    return "\n".join(lines)


# --------------------------------------------------------------------------------------------------------------------
# 3. Raw HTTP client and server launcher (real server; used by the security and browser tests)
# --------------------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class RawHttpResponse:
    status: int
    headers: dict[str, str]
    body_bytes: bytes

    def body_json(self) -> Any:
        return json.loads(self.body_bytes.decode("utf-8"))


def gui_backend_skip_reason() -> str | None:
    """None when lane A's backend is in this tree; otherwise the explicit reason a real-server test skips with."""
    try:
        app_module = importlib.import_module("tools.ffn_observatory.server.app")
    except ImportError as error:
        return f"tools.ffn_observatory.server.app cannot be imported: {error}"
    if "session_token" not in inspect.signature(app_module.create_server).parameters:
        return "create_server() has no session_token parameter: lane A (GUI backend) is not merged into this tree"
    if importlib.util.find_spec("tools.ffn_observatory.gui.registry_loader") is None:
        return "tools/ffn_observatory/gui/registry_loader.py is missing: lane A (GUI backend) is not merged"
    return None


def observatory_launcher_skip_reason() -> str | None:
    if not OBSERVATORY_LAUNCHER_PATH.is_file():
        return "observatory.sh is missing: lane F (launcher) is not merged into this tree"
    return None


def find_free_loopback_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe_socket:
        probe_socket.bind(("127.0.0.1", 0))
        return int(probe_socket.getsockname()[1])


def raw_http_request(
    port: int,
    method: str,
    path: str,
    *,
    headers: Mapping[str, str] | None = None,
    body_bytes: bytes | None = None,
    timeout_seconds: float = 20.0,
) -> RawHttpResponse:
    """One HTTP/1.1 request with exactly the headers given (Host defaults to the loopback host:port)."""
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout_seconds)
    try:
        request_headers = {"Host": f"127.0.0.1:{port}"}
        request_headers.update(headers or {})
        connection.request(method, path, body=body_bytes, headers=request_headers)
        response = connection.getresponse()
        response_headers = {name.lower(): value for name, value in response.getheaders()}
        return RawHttpResponse(status=response.status, headers=response_headers, body_bytes=response.read())
    finally:
        connection.close()


def json_post_headers(session_token: str | None, *, origin_port: int | None = None) -> dict[str, str]:
    headers = {"Content-Type": "application/json"}
    if session_token is not None:
        headers["X-Observatory-Token"] = session_token
    if origin_port is not None:
        headers["Origin"] = f"http://127.0.0.1:{origin_port}"
    return headers


def fetch_session_token(port: int) -> str:
    """The token is injected into ``GET /`` as a meta tag, only after the Host/Origin checks pass."""
    response = raw_http_request(port, "GET", "/")
    if response.status != 200:
        raise RuntimeError(f"GET / returned {response.status}; cannot read the session token")
    match = re.search(r'<meta name="observatory-session-token" content="([0-9a-f]{16,})"', response.body_bytes.decode("utf-8"))
    if match is None:
        raise RuntimeError("GET / did not inject <meta name=\"observatory-session-token\">")
    return match.group(1)


def assert_error_envelope(response: RawHttpResponse) -> None:
    """Every non-2xx response must carry the error envelope from INTERFACES.md section 2."""
    if response.status < 400:
        raise AssertionError(f"expected an error status, got {response.status}")
    document = response.body_json()
    missing = [key for key in ERROR_ENVELOPE_KEYS if key not in document]
    if missing or not isinstance(document["error"], str) or not document["error"].strip():
        raise AssertionError(f"status {response.status} body lacks the error envelope keys {missing}: {document}")


@dataclass
class RunningGuiServer:
    port: int
    process: subprocess.Popen
    base_url: str
    session_token: str


def wait_until_health_endpoint_answers(port: int, timeout_seconds: float = 30.0) -> None:
    deadline_monotonic = time.monotonic() + timeout_seconds
    while time.monotonic() < deadline_monotonic:
        try:
            if raw_http_request(port, "GET", "/api/health", timeout_seconds=2.0).status == 200:
                return
        except OSError:
            pass
        time.sleep(0.2)
    raise RuntimeError(f"GET /api/health on port {port} did not answer within {timeout_seconds} s")


def start_gui_server_on_run_root(run_root: Path) -> RunningGuiServer:
    """Start the real server (same entry point the CLI uses) on a free loopback port and wait for /api/health."""
    port = find_free_loopback_port()
    environment = {**os.environ, "PYTHONPATH": str(REPOSITORY_ROOT)}
    process = subprocess.Popen(
        [sys.executable, "-m", "tools.ffn_observatory", "serve", "--run", str(run_root), "--port", str(port)],
        cwd=REPOSITORY_ROOT, env=environment, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
    )
    try:
        wait_until_health_endpoint_answers(port)
    except RuntimeError:
        process.kill()
        _, stderr_bytes = process.communicate(timeout=10)
        raise RuntimeError(f"server failed to start: {stderr_bytes.decode('utf-8', 'replace')[-2000:]}") from None
    return RunningGuiServer(port=port, process=process, base_url=f"http://127.0.0.1:{port}",
                            session_token=fetch_session_token(port))


def stop_gui_server(server: RunningGuiServer) -> None:
    if server.process.poll() is None:
        server.process.terminate()
        try:
            server.process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            server.process.kill()
            server.process.wait(timeout=10)


def scratch_directory_under_build(name: str) -> Path:
    """A fresh directory under <repo>/build/ffn_gui_tests/<name>; the only place these tests write."""
    directory = REPOSITORY_ROOT / "build" / "ffn_gui_tests" / name
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def iterate_registered_path_parameters(actions: Mapping[str, Any]) -> Iterable[tuple[str, Any]]:
    """(action_id, parameter) for every path-kind parameter of every registered action."""
    path_kind_values = {"existing_path_in_repo", "new_output_path_in_build", "run_directory"}
    for action_id, action in sorted(actions.items()):
        for parameter in action.parameters:
            if parameter.kind.value in path_kind_values:
                yield action_id, parameter


# --------------------------------------------------------------------------------------------------------------------
# 4. Launcher and page routes for the browser tests (lane F's observatory.sh; the only terminal step of the GUI)
# --------------------------------------------------------------------------------------------------------------------

GUI_PAGE_HASH_ROUTES = (
    "#/home", "#/explore", "#/runs", "#/prompt-lab", "#/research", "#/experiments", "#/jobs", "#/setup", "#/guide",
)
OBSERVATORY_URL_LINE_PREFIX = "OBSERVATORY_URL="
LAUNCHER_START_TIMEOUT_SECONDS = 600.0


@dataclass
class RunningObservatoryLauncher:
    process: subprocess.Popen
    url: str


def clean_observatory_build_directories(*directory_names: str) -> list[Path]:
    """Remove named build/ subdirectories so a test starts from a clean state. Symlinks are refused, never followed."""
    removed: list[Path] = []
    for directory_name in directory_names:
        directory = REPOSITORY_ROOT / "build" / directory_name
        if directory.is_symlink():
            raise RuntimeError(f"{directory} is a symlink; refusing to clean it")
        if directory.exists():
            shutil.rmtree(directory)
            removed.append(directory)
    return removed


def start_observatory_launcher() -> RunningObservatoryLauncher:
    """Run ``./observatory.sh --yes --no-browser`` and return its URL from the ``OBSERVATORY_URL=`` line it prints."""
    import queue
    import threading

    process = subprocess.Popen(
        ["bash", str(OBSERVATORY_LAUNCHER_PATH), "--yes", "--no-browser"], cwd=REPOSITORY_ROOT,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, start_new_session=True,
    )
    output_lines: queue.Queue[str] = queue.Queue()

    def pump_output_lines() -> None:
        assert process.stdout is not None
        for line in process.stdout:
            output_lines.put(line.rstrip("\n"))

    threading.Thread(target=pump_output_lines, daemon=True).start()
    deadline_monotonic = time.monotonic() + LAUNCHER_START_TIMEOUT_SECONDS
    seen_lines: list[str] = []
    while time.monotonic() < deadline_monotonic:
        try:
            line = output_lines.get(timeout=1.0)
        except queue.Empty:
            if process.poll() is not None:
                break
            continue
        seen_lines.append(line)
        if line.startswith(OBSERVATORY_URL_LINE_PREFIX):
            return RunningObservatoryLauncher(process=process, url=line[len(OBSERVATORY_URL_LINE_PREFIX):].strip())
    stop_observatory_launcher(RunningObservatoryLauncher(process=process, url=""))
    raise RuntimeError("observatory.sh did not print OBSERVATORY_URL= in time; last output:\n" + "\n".join(seen_lines[-30:]))


def stop_observatory_launcher(launcher: RunningObservatoryLauncher) -> None:
    """Ctrl+C equivalent: SIGINT to the launcher's process group, so the shutdown path (job cancel) runs."""
    if launcher.process.poll() is not None:
        return
    os.killpg(launcher.process.pid, signal.SIGINT)
    try:
        launcher.process.wait(timeout=60)
    except subprocess.TimeoutExpired:
        os.killpg(launcher.process.pid, signal.SIGKILL)
        launcher.process.wait(timeout=10)
        raise RuntimeError("observatory.sh did not exit within 60 s of SIGINT; it was killed") from None


def observatory_origin_from_printed_url(printed_url: str) -> str:
    """``OBSERVATORY_URL=http://127.0.0.1:8000/#/home`` -> ``http://127.0.0.1:8000`` (the launcher prints a hash route)."""
    origin = printed_url.split("#", 1)[0].rstrip("/")
    if not re.fullmatch(r"https?://(127\.0\.0\.1|localhost):\d+", origin):
        raise ValueError(f"not a loopback observatory URL: {printed_url!r}")
    return origin


def observatory_route_url(printed_url: str, route: str) -> str:
    """Absolute URL for a hash route, e.g. ``route='#/runs'``. Never appends a route to a URL that has a hash already."""
    if not route.startswith("#/"):
        raise ValueError(f"route must start with '#/', got {route!r}")
    return f"{observatory_origin_from_printed_url(printed_url)}/{route}"
