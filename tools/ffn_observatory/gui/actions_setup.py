"""Setup actions exposed by the Observatory registry."""

from __future__ import annotations

from tools.ffn_observatory.gui.registry import (
    ActionDefinition,
    NavigationCategory,
    ParameterDefinition,
    ParameterKind,
    ResultSpec,
    RuntimeClass,
    SideEffectClass,
)

_MAKE_TARGETS = (
    ("fast", "make:fast"),
    ("emulator", "make:emulator"),
    ("browser", "make:browser"),
    ("viewer-check", "make:viewer-check"),
)


def _make_action(target: str, capability_id: str) -> ActionDefinition:
    related_troubleshooting_ids = {
        "fast": ("troubleshooting:05", "troubleshooting:06", "troubleshooting:09"),
        "viewer-check": ("troubleshooting:10",),
    }.get(target, ())
    return ActionDefinition(
        action_id=f"setup.tests_{target.replace('-', '_')}",
        title=f"Run {target} checks",
        category=NavigationCategory.SETUP,
        group="Project checks",
        description=f"Run make -C tests {target} in this repository.",
        base_argv=("-m", "tools.ffn_observatory.gui.runners.setup_job", "make", target),
        side_effect_class=SideEffectClass.LONG_COMPUTE,
        runtime_class=RuntimeClass.MINUTES,
        result=ResultSpec(),
        satisfies_capability_ids=(capability_id, *related_troubleshooting_ids),
        confirmation_text=f"Run `make -C tests {target}`. It may take several minutes and write test outputs under build/.",
    )


ACTIONS: tuple[ActionDefinition, ...] = tuple(_make_action(*item) for item in _MAKE_TARGETS) + (
    ActionDefinition(
        action_id="setup.install_dependencies", title="Install pinned dependencies", category=NavigationCategory.SETUP,
        group="Install tools", description="Install pinned project requirements into this repository's .venv.",
        base_argv=("-m", "pip", "install", "-r", "requirements.txt", "-r", "requirements-observatory.txt"),
        side_effect_class=SideEffectClass.WRITES_BUILD_DIR, runtime_class=RuntimeClass.MINUTES,
        satisfies_capability_ids=("troubleshooting:10",),
    ),
    ActionDefinition(
        action_id="setup.install_chromium", title="Install Playwright Chromium", category=NavigationCategory.SETUP,
        group="Install tools", description="Install the Playwright Chromium test browser.",
        base_argv=("-m", "playwright", "install", "chromium"), side_effect_class=SideEffectClass.WRITES_BUILD_DIR,
        runtime_class=RuntimeClass.MINUTES, satisfies_capability_ids=("troubleshooting:10",),
    ),
    ActionDefinition(
        action_id="setup.link_shared_assets", title="Link shared assets", category=NavigationCategory.SETUP,
        group="Install tools", description="Create the documented shared-asset links for this worktree.",
        base_argv=("-m", "tools.ffn_observatory.gui.runners.setup_job", "link-assets"),
        side_effect_class=SideEffectClass.WRITES_REPO_STATE, runtime_class=RuntimeClass.SECONDS,
        satisfies_capability_ids=("troubleshooting:01",),
    ),
    ActionDefinition(
        action_id="setup.cleanup_generated", title="Clean generated data", category=NavigationCategory.SETUP,
        group="Storage", description="Delete one fixed, regenerable demo output directory.",
        base_argv=("-m", "tools.ffn_observatory.gui.runners.setup_job", "cleanup"),
        parameters=(ParameterDefinition(
            name="target", label="Generated directory", kind=ParameterKind.ENUM, cli_flag="--target",
            required=True, choices=("build/ffn_observatory/demo/fixture", "build/ffn_observatory/demo/run-a",
                                    "build/ffn_observatory/demo/run-b", "datasets/ffn_observatory_generated"),
        ),),
        side_effect_class=SideEffectClass.DESTRUCTIVE, runtime_class=RuntimeClass.SECONDS,
        satisfies_capability_ids=("troubleshooting:02", "troubleshooting:07"),
        confirmation_text=(
            "Delete exactly the selected directory, which must be one of: "
            "build/ffn_observatory/demo/fixture, build/ffn_observatory/demo/run-a, "
            "build/ffn_observatory/demo/run-b, or datasets/ffn_observatory_generated. "
            "No other path can be selected."
        ),
    ),
)
