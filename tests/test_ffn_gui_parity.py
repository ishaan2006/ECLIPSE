"""Parity test: every capability of the FFN Observatory is reachable from the browser GUI (lane G, item 1).

Discovery (tests/ffn_gui_support.py) walks the real tree: argparse parsers of every tools/ CLI (subcommands and every
long flag), library modules, shell scripts, Makefile targets, viewer control ids, quickstart steps and FEATURES.json.
Gap rules are documented on ``find_parity_gaps``.

Two kinds of test live here:

- Synthetic proofs (always run): they feed the gap detector a fake tree and check that it names the missing flag,
  capability or test. A parity test that cannot fail would be worthless, so these prove it can.
- The real-tree assertion: when ``FFN_GUI_PARITY_ENFORCE=1`` it must report zero gaps. Without that variable it is
  reported as xfail with the full gap list, so the leader can see the gaps without the fast suite going red. The
  leader sets the variable once lanes C-F are merged.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from tests.ffn_gui_support import (
    PARITY_ENFORCE_ENVIRONMENT_VARIABLE,
    REPOSITORY_ROOT,
    CliFlagSurface,
    DiscoveredSurfaces,
    RegistryNotMergedError,
    _test_node_resolves,
    describe_gaps_for_failure_message,
    discover_all_surfaces,
    discover_cli_surfaces,
    discover_make_capability_ids,
    discover_quickstart_capability_ids,
    discover_viewer_capability_ids,
    find_parity_gaps,
    load_coverage_capabilities,
    load_registered_actions,
)

registry_module = pytest.importorskip("tools.ffn_observatory.gui.registry")
ActionDefinition = registry_module.ActionDefinition
ParameterDefinition = registry_module.ParameterDefinition
ParameterKind = registry_module.ParameterKind
NavigationCategory = registry_module.NavigationCategory

SYNTHETIC_TEST_ID = "tests/test_ffn_gui_parity.py::test_synthetic_clean_tree_reports_no_gaps"


def _synthetic_action(action_id: str, capability_ids: tuple[str, ...], flags: tuple[str, ...]) -> object:
    return ActionDefinition(
        action_id=action_id, title=action_id, category=NavigationCategory.RUNS, group="synthetic",
        description="synthetic test action", base_argv=("-m", "tools.fake_tool"),
        parameters=tuple(
            ParameterDefinition(name=f"parameter_{index}", label=f"Parameter {index}", kind=ParameterKind.TEXT,
                                cli_flag=flag)
            for index, flag in enumerate(flags)
        ),
        satisfies_capability_ids=capability_ids,
    )


def _synthetic_coverage_entry(capability_id: str, *, gui_surface="runs page", exclusion=None,
                              test_id=SYNTHETIC_TEST_ID) -> dict:
    return {"capability_id": capability_id, "gui_surface": gui_surface, "exclusion": exclusion, "test_id": test_id}


def _synthetic_surfaces_with_one_flag(flag: str) -> DiscoveredSurfaces:
    surface = CliFlagSurface(capability_id="cli:tools.fake_tool", module_name="tools.fake_tool",
                             subcommand_path=(), flag=flag, discovered_by="build_parser")
    return DiscoveredSurfaces(cli_flags=[surface], cli_capability_ids={"cli:tools.fake_tool"})


# --------------------------------------------------------------------------------------------------------------------
# Synthetic proofs: the detector must be able to fail, and must be able to pass.
# --------------------------------------------------------------------------------------------------------------------


def test_synthetic_clean_tree_reports_no_gaps() -> None:
    gaps = find_parity_gaps(
        discovered=_synthetic_surfaces_with_one_flag("--new-flag"),
        actions={"fake.tool": _synthetic_action("fake.tool", ("cli:tools.fake_tool",), ("--new-flag",))},
        coverage_capabilities=[_synthetic_coverage_entry("cli:tools.fake_tool")],
    )
    assert gaps == []


def test_synthetic_extra_argparse_flag_is_reported_by_name() -> None:
    """A flag added to a CLI without a matching action parameter must be named in the failure."""
    gaps = find_parity_gaps(
        discovered=_synthetic_surfaces_with_one_flag("--brand-new-flag"),
        actions={"fake.tool": _synthetic_action("fake.tool", ("cli:tools.fake_tool",), ("--old-flag",))},
        coverage_capabilities=[_synthetic_coverage_entry("cli:tools.fake_tool")],
    )
    assert any("--brand-new-flag" in gap and "cli:tools.fake_tool" in gap for gap in gaps), gaps
    assert describe_gaps_for_failure_message(gaps).startswith("1 parity gap(s):")


def test_synthetic_missing_subcommand_is_reported_by_capability_id() -> None:
    surfaces = DiscoveredSurfaces(cli_capability_ids={"cli:tools.fake_tool:bundle.inspect"})
    gaps = find_parity_gaps(
        discovered=surfaces, actions={},
        coverage_capabilities=[_synthetic_coverage_entry("cli:tools.fake_tool:bundle.inspect")],
    )
    assert any("cli:tools.fake_tool:bundle.inspect has no action" in gap for gap in gaps), gaps


def test_synthetic_library_module_without_action_is_reported() -> None:
    surfaces = DiscoveredSurfaces(library_capability_ids={"library:tools.ffn_observatory.research.new_probe"})
    gaps = find_parity_gaps(
        discovered=surfaces, actions={},
        coverage_capabilities=[_synthetic_coverage_entry("library:tools.ffn_observatory.research.new_probe")],
    )
    assert any("library:tools.ffn_observatory.research.new_probe has no action" in gap for gap in gaps), gaps


def test_synthetic_action_referring_to_unknown_capability_is_reported() -> None:
    gaps = find_parity_gaps(
        discovered=DiscoveredSurfaces(),
        actions={"fake.tool": _synthetic_action("fake.tool", ("cli:tools.does_not_exist",), ())},
        coverage_capabilities=[],
    )
    assert any("action fake.tool refers to unknown capability cli:tools.does_not_exist" in gap for gap in gaps), gaps


def test_synthetic_null_gui_surface_without_auditor_exclusion_is_reported() -> None:
    coverage = [_synthetic_coverage_entry("script:old.sh", gui_surface=None, exclusion=None)]
    gaps = find_parity_gaps(discovered=DiscoveredSurfaces(), actions={}, coverage_capabilities=coverage)
    assert any("script:old.sh: gui_surface is null" in gap for gap in gaps), gaps


def test_synthetic_null_gui_surface_with_auditor_exclusion_is_accepted() -> None:
    coverage = [_synthetic_coverage_entry("script:old.sh", gui_surface=None,
                                          exclusion="proposed exclusion, approved by auditor on 2026-11-13")]
    gaps = find_parity_gaps(discovered=DiscoveredSurfaces(), actions={}, coverage_capabilities=coverage)
    assert not any("gui_surface is null" in gap for gap in gaps), gaps


def test_synthetic_unresolvable_test_id_is_reported() -> None:
    coverage = [_synthetic_coverage_entry("make:fast", test_id="tests/test_ffn_gui_parity.py::test_does_not_exist")]
    gaps = find_parity_gaps(discovered=DiscoveredSurfaces(), actions={}, coverage_capabilities=coverage)
    assert any("make:fast: test_id 'tests/test_ffn_gui_parity.py::test_does_not_exist' does not resolve" in gap
               for gap in gaps), gaps


def test_synthetic_missing_test_id_is_reported() -> None:
    coverage = [_synthetic_coverage_entry("make:fast", test_id=None)]
    gaps = find_parity_gaps(discovered=DiscoveredSurfaces(), actions={}, coverage_capabilities=coverage)
    assert any("make:fast: test_id None does not resolve" in gap for gap in gaps), gaps


def test_synthetic_ast_fallback_finds_flags_of_a_helper_built_parser(tmp_path: Path) -> None:
    """A module whose parser is built by a helper has no build_parser(): its flags are read statically."""
    tools_directory = tmp_path / "tools"
    tools_directory.mkdir()
    (tools_directory / "helper_built.py").write_text(
        "import argparse\n"
        "def _make(parser):\n"
        "    parser.add_argument('--zeta-flag', type=int)\n"
        "def main(argv=None):\n"
        "    parser = argparse.ArgumentParser()\n"
        "    _make(parser)\n"
        "    return 0\n",
        encoding="utf-8",
    )
    surfaces = discover_cli_surfaces(tmp_path)
    assert [(surface.capability_id, surface.flag, surface.discovered_by) for surface in surfaces] == [
        ("cli:tools.helper_built", "--zeta-flag", "ast")]


def test_discovery_ignores_files_without_argparse(tmp_path: Path) -> None:
    tools_directory = tmp_path / "tools"
    tools_directory.mkdir()
    (tools_directory / "plain.py").write_text("def run():\n    return 1\n", encoding="utf-8")
    assert discover_cli_surfaces(tmp_path) == []


def test_make_discovery_reads_real_targets_and_not_assignments() -> None:
    capability_ids = discover_make_capability_ids(REPOSITORY_ROOT / "tests" / "Makefile")
    assert {"make:fast", "make:browser", "make:viewer-check"} <= capability_ids
    assert not any("REPOSITORY_ROOT" in identifier or "VIRTUAL" in identifier for identifier in capability_ids)


# --------------------------------------------------------------------------------------------------------------------
# Real-tree discovery: these must find surfaces that exist in the repository today.
# --------------------------------------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def real_tree_surfaces() -> DiscoveredSurfaces:
    return discover_all_surfaces(REPOSITORY_ROOT)


def test_real_tree_discovery_finds_known_surfaces(real_tree_surfaces: DiscoveredSurfaces) -> None:
    flags_by_capability = {}
    for surface in real_tree_surfaces.cli_flags:
        flags_by_capability.setdefault(surface.capability_id, set()).add(surface.flag)
    assert {"--adapter", "--input-provenance"} <= flags_by_capability["cli:tools.ffn_observatory:collect"]
    assert "--explicit-inclusion" in flags_by_capability["cli:tools.ffn_observatory:bundle.export"]
    assert "cli:tools.ffn_observatory:serve" in real_tree_surfaces.cli_capability_ids
    assert "script:observe_prompt.sh" in real_tree_surfaces.script_capability_ids
    assert "make:fast" in real_tree_surfaces.make_capability_ids
    assert "viewer:run-select" in real_tree_surfaces.viewer_capability_ids
    assert "viewer:reset-camera" in real_tree_surfaces.viewer_capability_ids
    assert "quickstart:A2" in real_tree_surfaces.quickstart_capability_ids
    assert "feature:F01" in real_tree_surfaces.feature_capability_ids
    assert len(real_tree_surfaces.feature_capability_ids) == 145


def test_real_tree_quickstart_and_viewer_discovery_matches_source_text() -> None:
    quickstart_ids = discover_quickstart_capability_ids(REPOSITORY_ROOT / "docs" / "ffn_observatory" / "QUICKSTART.md")
    viewer_ids = discover_viewer_capability_ids(REPOSITORY_ROOT / "tools" / "ffn_observatory" / "viewer" / "index.html")
    assert "quickstart:A1" in quickstart_ids
    assert all(identifier.startswith("quickstart:") for identifier in quickstart_ids)
    assert "viewer:glossary-toggle-btn" in viewer_ids
    assert not any("viewer:section-" in identifier for identifier in viewer_ids), "headings are not controls"


def test_real_tree_coverage_file_lists_every_discovered_script_and_make_target(real_tree_surfaces) -> None:
    coverage_ids = {entry["capability_id"] for entry in load_coverage_capabilities()}
    assert real_tree_surfaces.make_capability_ids <= coverage_ids
    assert {"script:observe_prompt.sh", "script:serve_demo.sh"} <= coverage_ids


# --------------------------------------------------------------------------------------------------------------------
# Real-tree parity: reported by name; enforced once the leader sets FFN_GUI_PARITY_ENFORCE=1.
# --------------------------------------------------------------------------------------------------------------------


def _real_tree_gaps(real_tree_surfaces: DiscoveredSurfaces) -> list[str]:
    try:
        actions = load_registered_actions()
    except RegistryNotMergedError as error:
        actions = {}
        registry_gap = [str(error)]
    else:
        registry_gap = []
    gaps = registry_gap + find_parity_gaps(
        discovered=real_tree_surfaces, actions=actions, coverage_capabilities=load_coverage_capabilities(),
        test_node_resolves=_test_node_resolves,
    )
    return gaps


def test_real_tree_parity_gaps_are_zero(real_tree_surfaces: DiscoveredSurfaces) -> None:
    gaps = _real_tree_gaps(real_tree_surfaces)
    if os.environ.get(PARITY_ENFORCE_ENVIRONMENT_VARIABLE) == "1":
        assert gaps == [], describe_gaps_for_failure_message(gaps)
        return
    if gaps:
        pytest.xfail(
            f"not enforced yet ({PARITY_ENFORCE_ENVIRONMENT_VARIABLE} is not 1). "
            + describe_gaps_for_failure_message(gaps, maximum_lines=15)
        )
    assert gaps == []

