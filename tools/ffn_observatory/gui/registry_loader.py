"""Collects every ActionDefinition from the four lane modules and validates each one (fail fast at server start)."""

from __future__ import annotations

import importlib

from tools.ffn_observatory.gui.registry import ActionDefinition, validate_action_definition

ACTION_MODULE_NAMES = ("actions_runs", "actions_research_a", "actions_research_b", "actions_setup")


def load_all_actions() -> dict[str, ActionDefinition]:
    registry: dict[str, ActionDefinition] = {}
    action_origin_module_by_id: dict[str, str] = {}
    for module_name in ACTION_MODULE_NAMES:
        module = importlib.import_module(f"tools.ffn_observatory.gui.{module_name}")
        actions = getattr(module, "ACTIONS", None)
        if not isinstance(actions, tuple):
            raise TypeError(f"tools/ffn_observatory/gui/{module_name}.py must define ACTIONS as a tuple of ActionDefinition")
        for action in actions:
            if not isinstance(action, ActionDefinition):
                raise TypeError(f"{module_name}.ACTIONS contains {type(action).__name__}; every entry must be an ActionDefinition")
            validate_action_definition(action)
            if action.action_id in registry:
                raise ValueError(
                    f"action_id {action.action_id!r} is defined in both {action_origin_module_by_id[action.action_id]} "
                    f"and {module_name}. Rename one of them so every action_id is unique."
                )
            registry[action.action_id] = action
            action_origin_module_by_id[action.action_id] = module_name
    return registry
