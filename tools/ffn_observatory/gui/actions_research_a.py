"""GUI action definitions for research tools owned by lane D."""

from __future__ import annotations

import json
from pathlib import Path

from tools.ffn_observatory.gui.registry import (
    ActionDefinition,
    NavigationCategory,
    ParameterDefinition,
    ParameterKind,
    ResultParser,
    ResultRenderer,
    ResultSpec,
    RuntimeClass,
    SideEffectClass,
)
from tools.ffn_observatory.gui.runners.library_call import ALLOWLIST


def _parameter_kind(parameter: dict[str, object]) -> ParameterKind:
    if parameter.get("choices") and isinstance(parameter["choices"], list):
        return ParameterKind.ENUM
    if parameter["value_type"] == "bool_flag":
        return ParameterKind.BOOLEAN
    if parameter["value_type"] == "int":
        return ParameterKind.INTEGER
    if parameter["value_type"] == "float":
        return ParameterKind.NUMBER
    if parameter["is_path"]:
        if parameter["parameter_name"] in {"out", "output"}:
            return ParameterKind.NEW_OUTPUT_PATH_IN_BUILD
        return ParameterKind.EXISTING_PATH_IN_REPO
    return ParameterKind.TEXT


def _resolved_default(parameter: dict[str, object]) -> object:
    default = parameter["default"]
    if isinstance(default, dict):
        return None
    return default


def _build_action(capability: dict[str, object]) -> ActionDefinition:
    capability_id = str(capability["capability_id"])
    module_name = str(capability["entry_point"]).removesuffix(".py").replace("/", ".")
    argv = list(capability["argv_shape"])
    base_argv = tuple(argv[1:])
    parameters: list[ParameterDefinition] = []
    positional_index = 0
    declared_parameters = list(capability["parameters"])
    if module_name == "tools.ffn_observatory.research.statistics":
        declared_parameters = _statistics_parameters(capability, declared_parameters)
    intentionally_omitted_flags: tuple[str, ...] = ()
    omission_reason = ""
    if module_name == "tools.ffn_observatory.research.emulator":
        intentionally_omitted_flags = ("--program", "--rom", "--cemu-headless", "--send-archive", "--send")
        omission_reason = "TI program, ROM, emulator executable and state transfer paths are sensitive binary inputs and are never accepted by GUI forms; the wrapped CLI resolves its defaults."
        declared_parameters = [parameter for parameter in declared_parameters if parameter["flags"] and parameter["flags"][0] not in intentionally_omitted_flags]
    for parameter in declared_parameters:
        raw_choices = parameter.get("choices")
        choices = tuple(raw_choices) if isinstance(raw_choices, list) else ()
        if isinstance(raw_choices, dict):
            # Helper-generated choices are resolved by argparse at invocation time.
            choices = ()
        has_flag = bool(parameter["flags"])
        kind = _parameter_kind(parameter)
        is_repeatable = parameter["nargs"] == "+" or parameter["action"] == "append"
        default = _resolved_default(parameter)
        required = bool(parameter["required"] and default is None)
        if has_flag and not is_repeatable and parameter["flags"][0] and kind is not ParameterKind.BOOLEAN:
            flag = parameter["flags"][0]
        else:
            flag = parameter["flags"][0] if has_flag else None
        if flag is None:
            field_position = positional_index
            positional_index += 1
        else:
            field_position = None
        if kind is ParameterKind.ENUM and not choices:
            kind = ParameterKind.TEXT
        parameters.append(ParameterDefinition(
            name=str(parameter["parameter_name"]),
            label=str(parameter["parameter_name"]).replace("_", " ").title(),
            kind=kind,
            cli_flag=flag,
            positional_index=field_position,
            required=required,
            default=default,
            help_text=str(parameter.get("help") or ""),
            advanced=parameter["parameter_name"] in {"rom", "cemu_headless"},
            choices=choices,
            repeatable=is_repeatable,
        ))
    if ":" in capability_id:
        action_name = capability_id.split(":", 1)[1].replace(":", ".").replace("-", "_")
    else:
        action_name = module_name.rsplit(".", 1)[-1]
    action_id = f"research.{action_name}"
    title = action_name.replace("_", " ").replace(".", " / ").title()
    result_file_name = next((p.name for p in parameters if p.name in {"output", "out"} and p.kind is ParameterKind.NEW_OUTPUT_PATH_IN_BUILD), None)
    renderer = ResultRenderer.JSON if result_file_name else ResultRenderer.TEXT
    parser = ResultParser.JSON_OUTPUT_FILE if result_file_name else ResultParser.TEXT_LINES
    return ActionDefinition(
        action_id=action_id,
        title=title,
        category=NavigationCategory.RESEARCH,
        group="Research tools",
        description=f"Run {module_name} with its documented CLI options. Output and input paths are sandboxed.",
        base_argv=base_argv,
        parameters=tuple(parameters),
        side_effect_class=SideEffectClass.WRITES_BUILD_DIR if result_file_name else SideEffectClass.READ_ONLY,
        runtime_class=RuntimeClass.MINUTES if capability["runtime_class"] == "unclassified" else RuntimeClass.SECONDS,
        result=ResultSpec(renderer=renderer, parser=parser, result_file_parameter_name=result_file_name),
        satisfies_capability_ids=(capability_id,),
        guard_ids=("R52",) if any(marker in module_name for marker in ("split_leak", "probe_audit", "monitor_probe", "taxonomy", "probe_features", "probe_split")) else (),
        intentionally_omitted_flags=intentionally_omitted_flags,
        omission_reason=omission_reason,
    )


def _statistics_parameters(capability: dict[str, object], parameters: list[dict[str, object]]) -> list[dict[str, object]]:
    command = capability["capability_id"].rsplit(":", 1)[1]
    if command not in {"power", "sample-size"}:
        return parameters
    shared = [
        ("gain_pp", "--gain-pp", "float", True, None, "expected net gain, percentage points"),
        ("discordance", "--discordance", "float", True, None, "discordant fraction of rows"),
        ("alpha", "--alpha", "float", False, 0.05, ""),
        ("sidedness", "--sidedness", "str", False, "one_sided", ""),
        ("net_gain_rule", "--net-gain-rule", "str", False, "absolute_rows", ""),
        ("min_net_gain_rows", "--min-net-gain-rows", "float", False, 5, ""),
        ("min_net_gain_rate", "--min-net-gain-rate", "float", False, 0.0, ""),
    ]
    commands = {
        "power": shared + [("rows", "--rows", "int", True, None, "")],
        "sample-size": shared + [
            ("target_power", "--target-power", "float", False, 0.8, ""),
            ("max_rows", "--max-rows", "int", False, 2000, ""),
            ("grid_step", "--grid-step", "int", False, 10, ""),
        ],
    }
    current_by_name = {parameter["parameter_name"]: parameter for parameter in parameters}
    for name, flag, value_type, required, default, help_text in commands[command]:
        current_by_name[name] = {
            "parameter_name": name, "flags": [flag], "is_positional": False,
            "value_type": value_type, "required": required, "default": default,
            "choices": None, "action": None, "nargs": None, "help": help_text, "is_path": False,
        }
    return list(current_by_name.values())


def _coverage_capabilities() -> list[dict[str, object]]:
    coverage_path = Path(__file__).resolve().parents[3] / "agent_state" / "ffn_gui" / "COVERAGE.json"
    coverage = json.loads(coverage_path.read_text(encoding="utf-8"))
    return [item for item in coverage["capabilities"] if item.get("lane") == "D" and item["kind"] == "cli_entry_point"]


def _library_actions() -> tuple[ActionDefinition, ...]:
    coverage_path = Path(__file__).resolve().parents[3] / "agent_state" / "ffn_gui" / "COVERAGE.json"
    coverage = json.loads(coverage_path.read_text(encoding="utf-8"))
    feature_links: dict[str, list[str]] = {}
    for capability in coverage["capabilities"]:
        if capability["kind"] == "feature":
            for linked_id in capability.get("linked_capability_ids", []):
                feature_links.setdefault(linked_id, []).append(capability["capability_id"])
    actions: list[ActionDefinition] = []
    for capability in coverage["capabilities"]:
        if capability.get("lane") != "D" or capability["kind"] != "library_module":
            continue
        module_name = str(capability["entry_point"]).removesuffix(".py").replace("/", ".")
        pairs = sorted(pair for pair in ALLOWLIST if pair[0] == module_name)
        if pairs:
            for module, function in pairs:
                parameters = (ParameterDefinition(
                    name="arguments_json", label="Function arguments (JSON)", kind=ParameterKind.MULTILINE_TEXT,
                    cli_flag="--arguments-json", required=True,
                    help_text=f"JSON object for allowlisted {function}; fields validated against its declared schema.",
                ),)
                selected_features = tuple(feature_links.get(capability["capability_id"], []))
                actions.append(ActionDefinition(
                    action_id=f"research.library_{module_name.rsplit('.', 1)[-1]}_{function}",
                    title=f"{module_name.rsplit('.', 1)[-1].replace('_', ' ').title()}: {function.replace('_', ' ')}",
                    category=NavigationCategory.RESEARCH,
                    group="Library research functions",
                    description=(
                        f"Call the approved {function} entry point using JSON arguments. "
                        "Other public functions in this module remain available programmatically. "
                        "Inputs are validated against the function schema; module/function names cannot be selected freely."
                    ),
                    base_argv=("-m", "tools.ffn_observatory.gui.runners.library_call", "--module", module, "--function", function),
                    parameters=parameters,
                    side_effect_class=SideEffectClass.READ_ONLY,
                    result=ResultSpec(renderer=ResultRenderer.JSON, parser=ResultParser.JSON_STDOUT),
                    satisfies_capability_ids=(capability["capability_id"], *selected_features),
                    guard_ids=("R52",) if module_name.endswith(("probe_audit", "probe_features", "probe_split", "monitor_probe")) else (),
                ))
        else:
            function_schemas = {function: schema for (module, function), schema in ALLOWLIST.items() if module == module_name}
            if not function_schemas:
                continue
    return tuple(actions)


ACTIONS: tuple[ActionDefinition, ...] = tuple(_build_action(item) for item in _coverage_capabilities()) + _library_actions()

