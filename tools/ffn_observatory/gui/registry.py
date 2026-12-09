"""Declarative action registry types (CONTRACT, owned by the swarm leader; lanes add entries, never edit this file).

One ActionDefinition describes one runnable capability: how the GUI renders its form, how its argv list is built,
what it may touch, and which COVERAGE.json capability ids it satisfies. Nothing here executes anything.
Security rules enforced here: argv is always a list; single-valued long flags are emitted as one '--flag=value' element;
positional and repeatable values never begin with '-'; paths are resolved through a SandboxPolicy supplied by the server.
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any, Protocol


class ParameterKind(StrEnum):
    TEXT = "text"                      # free text; never starts with "-" when positional
    MULTILINE_TEXT = "multiline_text"  # prompts; passed as one argv element
    INTEGER = "integer"                # int_range when minimum/maximum are set
    NUMBER = "number"                  # float
    BOOLEAN = "boolean"                # presence flag (store_true)
    ENUM = "enum"
    EXISTING_PATH_IN_REPO = "existing_path_in_repo"   # file or directory that must exist inside sandbox roots
    NEW_OUTPUT_PATH_IN_BUILD = "new_output_path_in_build"  # must NOT exist, parent must be inside build/
    RUN_DIRECTORY = "run_directory"    # a saved run directory (has manifest + database)
    BANK_IDENTIFIER = "bank_identifier"  # e.g. layer:2/routed:1, validated against ^[A-Za-z0-9:_/\-.]+$


class SideEffectClass(StrEnum):
    READ_ONLY = "read_only"
    WRITES_BUILD_DIR = "writes_build_dir"
    WRITES_REPO_STATE = "writes_repo_state"
    LONG_COMPUTE = "long_compute"
    DESTRUCTIVE = "destructive"


class RuntimeClass(StrEnum):
    INSTANT = "instant"
    SECONDS = "seconds"
    MINUTES = "minutes"
    LONG_RUNNING = "long_running"


class ResultRenderer(StrEnum):
    TABLE = "table"
    JSON = "json"
    MARKDOWN = "markdown"
    IMAGE = "image"
    DOWNLOAD = "download"
    RUN_LINK = "run_link"
    TEXT = "text"   # plain log text, default fallback


class ResultParser(StrEnum):
    TEXT_LINES = "text_lines"            # stdout shown verbatim
    KEY_VALUE_LINES = "key_value_lines"  # "a=b c=d" tokens per line -> table
    JSON_STDOUT = "json_stdout"          # whole stdout is one JSON document
    JSON_OUTPUT_FILE = "json_output_file"  # read the file named by `result_file_parameter_name`
    CSV_OUTPUT_FILE = "csv_output_file"


class NavigationCategory(StrEnum):
    RUNS = "runs"
    PROMPT_LAB = "prompt_lab"
    RESEARCH = "research"
    EXPERIMENTS = "experiments"
    SETUP = "setup"


MAXIMUM_TEXT_LENGTH_CHARACTERS = 20000
BANK_IDENTIFIER_PATTERN = re.compile(r"^[A-Za-z0-9:_/.\-]{1,128}$")


class ParameterValidationError(ValueError):
    """Raised with the offending parameter name; the API turns this into HTTP 400 {parameter, message}."""

    def __init__(self, parameter_name: str, message: str) -> None:
        super().__init__(f"{parameter_name}: {message}")
        self.parameter_name = parameter_name
        self.message = message


class SandboxPolicy(Protocol):
    """Implemented by lane A (fs_sandbox.py). All methods raise ParameterValidationError-compatible ValueError."""

    def resolve_existing_path(self, path_text: str) -> Path: ...
    def resolve_new_output_path(self, path_text: str) -> Path: ...
    def resolve_run_directory(self, path_text: str) -> Path: ...


@dataclass(frozen=True)
class ParameterDefinition:
    name: str                                  # snake_case, unique within the action; matches argparse dest
    label: str
    kind: ParameterKind
    cli_flag: str | None = None                # e.g. "--epsilon"; None = positional (see positional_index)
    positional_index: int | None = None
    required: bool = False
    default: Any = None
    help_text: str = ""
    advanced: bool = False                     # shown under the "Advanced" fold
    choices: tuple[str, ...] = ()
    minimum: float | None = None
    maximum: float | None = None
    repeatable: bool = False                   # nargs="+" / action=append: value is a list
    allowed_extensions: tuple[str, ...] = ()   # for path kinds; lowercase with dot
    emits_flag_only_when_true: bool = True     # BOOLEAN
    subcommand_scope: str = ""                 # informational, e.g. "bundle export"


@dataclass(frozen=True)
class ResultSpec:
    renderer: ResultRenderer = ResultRenderer.TEXT
    parser: ResultParser = ResultParser.TEXT_LINES
    result_file_parameter_name: str | None = None   # which parameter's path holds the output file/dir
    run_directory_parameter_name: str | None = None  # if the action creates a run, name the parameter holding it
    download_parameter_names: tuple[str, ...] = ()


ArgvBuilder = Callable[[Mapping[str, Any]], Sequence[str]]


@dataclass(frozen=True)
class ActionDefinition:
    action_id: str                         # stable slug, e.g. "runs.collect"; unique across the registry
    title: str
    category: NavigationCategory
    group: str                             # section title inside the category page, e.g. "Failure analysis"
    description: str                       # plain English, what it does and what it writes
    base_argv: tuple[str, ...]             # e.g. ("-m", "tools.ffn_observatory", "collect"); interpreter is added by the job runner
    parameters: tuple[ParameterDefinition, ...] = ()
    side_effect_class: SideEffectClass = SideEffectClass.READ_ONLY
    runtime_class: RuntimeClass = RuntimeClass.SECONDS
    result: ResultSpec = field(default_factory=ResultSpec)
    satisfies_capability_ids: tuple[str, ...] = ()   # COVERAGE.json capability_id values this action covers
    guard_ids: tuple[str, ...] = ()        # e.g. ("R52",), informational; the CLI itself enforces the guard
    exclusive_resource: str | None = None  # e.g. "gpu_slot"; at most one running job per resource name
    confirmation_text: str | None = None   # required (non-empty) when side effect is destructive or long_compute
    argv_builder: ArgvBuilder | None = None  # only when generic building cannot express the CLI
    intentionally_omitted_flags: tuple[str, ...] = ()  # CLI flags deliberately not in the form (e.g. TI ROM paths); each is listed for auditor approval
    omission_reason: str = ""  # required when intentionally_omitted_flags is non-empty

    @property
    def requires_confirmation(self) -> bool:
        return self.side_effect_class in (SideEffectClass.DESTRUCTIVE, SideEffectClass.LONG_COMPUTE)


def validate_action_definition(action: ActionDefinition) -> None:
    """Fail fast on malformed registry data. Called by the registry loader for every action at import time."""
    if not re.fullmatch(r"[a-z0-9_]+(\.[a-z0-9_]+)+", action.action_id):
        raise ValueError(f"action_id {action.action_id!r} must look like 'runs.collect'")
    if not action.satisfies_capability_ids:
        raise ValueError(f"{action.action_id}: satisfies_capability_ids must not be empty")
    if action.requires_confirmation and not (action.confirmation_text or "").strip():
        raise ValueError(f"{action.action_id}: {action.side_effect_class} actions need confirmation_text")
    if action.intentionally_omitted_flags and not action.omission_reason.strip():
        raise ValueError(f"{action.action_id}: intentionally_omitted_flags need omission_reason")
    seen_names: set[str] = set()
    seen_flags: set[str] = set()
    for parameter in action.parameters:
        if parameter.name in seen_names:
            raise ValueError(f"{action.action_id}: duplicate parameter {parameter.name}")
        seen_names.add(parameter.name)
        if (parameter.cli_flag is None) == (parameter.positional_index is None):
            raise ValueError(f"{action.action_id}.{parameter.name}: exactly one of cli_flag / positional_index is required")
        if parameter.cli_flag is not None:
            if not parameter.cli_flag.startswith("-") or parameter.cli_flag in seen_flags:
                raise ValueError(f"{action.action_id}.{parameter.name}: bad or duplicate cli_flag {parameter.cli_flag!r}")
            seen_flags.add(parameter.cli_flag)
        if parameter.kind is ParameterKind.ENUM and not parameter.choices:
            raise ValueError(f"{action.action_id}.{parameter.name}: enum needs choices")
    if action.result.result_file_parameter_name and action.result.result_file_parameter_name not in seen_names:
        raise ValueError(f"{action.action_id}: result_file_parameter_name names an unknown parameter")


def _validate_one_value(parameter: ParameterDefinition, value: Any, sandbox: SandboxPolicy) -> Any:
    name = parameter.name
    kind = parameter.kind
    if kind is ParameterKind.BOOLEAN:
        if not isinstance(value, bool):
            raise ParameterValidationError(name, f"expected true or false, got {value!r}")
        return value
    if kind is ParameterKind.INTEGER:
        if isinstance(value, bool) or not isinstance(value, int):
            raise ParameterValidationError(name, f"expected a whole number, got {value!r}")
        number: float = value
    elif kind is ParameterKind.NUMBER:
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ParameterValidationError(name, f"expected a finite number, got {value!r}")
        number = value
    else:
        if not isinstance(value, str):
            raise ParameterValidationError(name, f"expected text, got {type(value).__name__}")
        if "\x00" in value:
            raise ParameterValidationError(name, "contains a NUL byte")
        if len(value) > MAXIMUM_TEXT_LENGTH_CHARACTERS:
            raise ParameterValidationError(name, f"longer than {MAXIMUM_TEXT_LENGTH_CHARACTERS} characters")
    if kind in (ParameterKind.INTEGER, ParameterKind.NUMBER):
        if parameter.minimum is not None and number < parameter.minimum:
            raise ParameterValidationError(name, f"{number} is below the minimum {parameter.minimum}")
        if parameter.maximum is not None and number > parameter.maximum:
            raise ParameterValidationError(name, f"{number} is above the maximum {parameter.maximum}")
        return value
    if kind is ParameterKind.ENUM:
        if value not in parameter.choices:
            raise ParameterValidationError(name, f"{value!r} is not one of {list(parameter.choices)}")
        return value
    if kind is ParameterKind.BANK_IDENTIFIER:
        if not BANK_IDENTIFIER_PATTERN.fullmatch(value) or value.startswith("-"):
            raise ParameterValidationError(name, f"{value!r} is not a valid bank identifier")
        return value
    if kind in (ParameterKind.TEXT, ParameterKind.MULTILINE_TEXT):
        if value.startswith("-") and (parameter.cli_flag is None or parameter.repeatable or not parameter.cli_flag.startswith("--")):
            raise ParameterValidationError(name, "this value may not start with '-' (it would be read as a flag)")
        return value
    try:
        if kind is ParameterKind.EXISTING_PATH_IN_REPO:
            resolved = sandbox.resolve_existing_path(value)
        elif kind is ParameterKind.NEW_OUTPUT_PATH_IN_BUILD:
            resolved = sandbox.resolve_new_output_path(value)
        else:
            resolved = sandbox.resolve_run_directory(value)
    except ValueError as error:
        raise ParameterValidationError(name, str(error)) from error
    if parameter.allowed_extensions and resolved.suffix.lower() not in parameter.allowed_extensions:
        raise ParameterValidationError(name, f"extension {resolved.suffix!r} not in {list(parameter.allowed_extensions)}")
    return str(resolved)


def validate_parameter_values(action: ActionDefinition, raw_values: Mapping[str, Any], sandbox: SandboxPolicy) -> dict[str, Any]:
    """Return validated values keyed by parameter name. Unknown keys, missing required values and bad types all raise."""
    known = {parameter.name for parameter in action.parameters}
    for key in raw_values:
        if key not in known:
            raise ParameterValidationError(str(key), f"unknown parameter for action {action.action_id}")
    validated: dict[str, Any] = {}
    for parameter in action.parameters:
        value = raw_values.get(parameter.name)
        if value is None or value == "":
            if parameter.required and parameter.default is None:
                raise ParameterValidationError(parameter.name, "is required")
            value = parameter.default
            if value is None:
                continue
        if parameter.repeatable:
            if not isinstance(value, list) or not value:
                raise ParameterValidationError(parameter.name, "expected a non-empty list")
            validated[parameter.name] = [_validate_one_value(parameter, item, sandbox) for item in value]
        else:
            validated[parameter.name] = _validate_one_value(parameter, value, sandbox)
    return validated


def build_argv_list(action: ActionDefinition, validated_values: Mapping[str, Any]) -> list[str]:
    """Build the argument vector (WITHOUT the interpreter) as a list of strings. Never joins into a shell string."""
    if action.argv_builder is not None:
        return [str(element) for element in action.argv_builder(validated_values)]
    argv = list(action.base_argv)
    positional_elements: list[tuple[int, list[str]]] = []
    for parameter in action.parameters:
        if parameter.name not in validated_values:
            continue
        value = validated_values[parameter.name]
        values = value if parameter.repeatable else [value]
        if parameter.kind is ParameterKind.BOOLEAN:
            if value and parameter.cli_flag is not None:
                argv.append(parameter.cli_flag)
            continue
        rendered = [str(item) for item in values]
        if parameter.cli_flag is not None and not parameter.repeatable and parameter.cli_flag.startswith("--"):
            argv.append(f"{parameter.cli_flag}={rendered[0]}")  # one element: a leading '-' in the value cannot become a flag
        elif parameter.cli_flag is not None:
            argv.append(parameter.cli_flag)
            argv.extend(rendered)
        else:
            assert parameter.positional_index is not None
            positional_elements.append((parameter.positional_index, rendered))
    for _, rendered in sorted(positional_elements):
        argv.extend(rendered)
    return argv


def action_to_public_dict(action: ActionDefinition) -> dict[str, Any]:
    """JSON shape served by GET /api/actions (no callables, no filesystem paths of the host)."""
    return {
        "action_id": action.action_id, "title": action.title, "category": action.category.value, "group": action.group,
        "description": action.description, "side_effect_class": action.side_effect_class.value,
        "runtime_class": action.runtime_class.value, "requires_confirmation": action.requires_confirmation,
        "confirmation_text": action.confirmation_text, "guard_ids": list(action.guard_ids),
        "satisfies_capability_ids": list(action.satisfies_capability_ids),
        "intentionally_omitted_flags": list(action.intentionally_omitted_flags), "omission_reason": action.omission_reason,
        "result": {"renderer": action.result.renderer.value, "parser": action.result.parser.value,
                   "result_file_parameter_name": action.result.result_file_parameter_name,
                   "run_directory_parameter_name": action.result.run_directory_parameter_name,
                   "download_parameter_names": list(action.result.download_parameter_names)},
        "parameters": [
            {"name": p.name, "label": p.label, "kind": p.kind.value, "cli_flag": p.cli_flag, "required": p.required,
             "default": p.default, "help_text": p.help_text, "advanced": p.advanced, "choices": list(p.choices),
             "minimum": p.minimum, "maximum": p.maximum, "repeatable": p.repeatable,
             "allowed_extensions": list(p.allowed_extensions), "subcommand_scope": p.subcommand_scope}
            for p in action.parameters
        ],
    }
