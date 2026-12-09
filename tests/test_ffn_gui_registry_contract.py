"""Contract tests for tools/ffn_observatory/gui/registry.py (leader-owned; lanes add their own test files)."""

from __future__ import annotations

from pathlib import Path

import pytest

from tools.ffn_observatory.gui.registry import (
    ActionDefinition,
    NavigationCategory,
    ParameterDefinition,
    ParameterKind,
    ParameterValidationError,
    SideEffectClass,
    build_argv_list,
    validate_action_definition,
    validate_parameter_values,
)


class FakeSandbox:
    def resolve_existing_path(self, path_text: str) -> Path:
        if ".." in path_text:
            raise ValueError("path escapes the sandbox")
        return Path("/repo") / path_text

    def resolve_new_output_path(self, path_text: str) -> Path:
        return Path("/repo/build") / path_text

    def resolve_run_directory(self, path_text: str) -> Path:
        return Path("/repo/build") / path_text


def make_action(**overrides) -> ActionDefinition:
    parameters = (
        ParameterDefinition(name="run", label="Run", kind=ParameterKind.RUN_DIRECTORY, cli_flag="--run", required=True),
        ParameterDefinition(name="limit", label="Limit", kind=ParameterKind.INTEGER, cli_flag="--limit", default=32, minimum=0, maximum=100),
        ParameterDefinition(name="prompt", label="Prompt", kind=ParameterKind.TEXT, cli_flag="--prompt"),
        ParameterDefinition(name="verbose", label="Verbose", kind=ParameterKind.BOOLEAN, cli_flag="--verbose"),
        ParameterDefinition(name="word", label="Word", kind=ParameterKind.TEXT, positional_index=0),
    )
    fields = {
        "action_id": "runs.inspect", "title": "Inspect", "category": NavigationCategory.RUNS, "group": "Inspect",
        "description": "d", "base_argv": ("-m", "tools.ffn_observatory", "inspect"), "parameters": parameters,
        "satisfies_capability_ids": ("cli:x",),
    }
    fields.update(overrides)
    return ActionDefinition(**fields)


def test_argv_is_a_list_and_dash_prefixed_prompt_cannot_become_a_flag() -> None:
    action = make_action()
    validate_action_definition(action)
    values = validate_parameter_values(action, {"run": "r1", "prompt": "-rf /", "verbose": True, "word": "hello"}, FakeSandbox())
    argv = build_argv_list(action, values)
    assert argv == ["-m", "tools.ffn_observatory", "inspect", "--run=/repo/build/r1", "--limit=32", "--prompt=-rf /", "--verbose", "hello"]


def test_positional_value_starting_with_dash_is_rejected() -> None:
    with pytest.raises(ParameterValidationError) as caught:
        validate_parameter_values(make_action(), {"run": "r1", "word": "--evil"}, FakeSandbox())
    assert caught.value.parameter_name == "word"


@pytest.mark.parametrize(
    ("raw", "parameter"),
    [({"run": "r1", "limit": 101}, "limit"), ({"run": "r1", "limit": "5"}, "limit"), ({"run": "r1", "limit": True}, "limit"),
     ({}, "run"), ({"run": "r1", "bogus": 1}, "bogus"), ({"run": "r1", "prompt": "a\x00b"}, "prompt")],
)
def test_bad_values_name_the_offending_parameter(raw: dict, parameter: str) -> None:
    with pytest.raises(ParameterValidationError) as caught:
        validate_parameter_values(make_action(), raw, FakeSandbox())
    assert caught.value.parameter_name == parameter


def test_sandbox_escape_is_reported_against_the_path_parameter() -> None:
    action = make_action(parameters=(ParameterDefinition(name="source", label="S", kind=ParameterKind.EXISTING_PATH_IN_REPO, cli_flag="--source"),))
    with pytest.raises(ParameterValidationError, match="escapes"):
        validate_parameter_values(action, {"source": "../../etc/passwd"}, FakeSandbox())


def test_long_compute_without_confirmation_text_is_a_registry_error() -> None:
    with pytest.raises(ValueError, match="confirmation_text"):
        validate_action_definition(make_action(side_effect_class=SideEffectClass.LONG_COMPUTE))


def test_every_action_must_declare_the_coverage_ids_it_satisfies() -> None:
    with pytest.raises(ValueError, match="satisfies_capability_ids"):
        validate_action_definition(make_action(satisfies_capability_ids=()))
