import json
from pathlib import Path

import pytest

from tools.ffn_observatory.gui.actions_runs import ACTIONS
from tools.ffn_observatory.gui.registry import build_argv_list, validate_action_definition, validate_parameter_values

ROOT = Path(__file__).resolve().parents[1]
CAPABILITIES = {
    capability["capability_id"]: capability
    for capability in json.loads((ROOT / "agent_state/ffn_gui/COVERAGE.json").read_text())["capabilities"]
}


class Sandbox:
    def resolve_existing_path(self, value):
        return Path("/repo") / value

    def resolve_new_output_path(self, value):
        return Path("/repo/build") / value

    def resolve_run_directory(self, value):
        return Path("/repo/build") / value


def action(action_id):
    return next(item for item in ACTIONS if item.action_id == action_id)


def argv(action_id, values):
    definition = action(action_id)
    return build_argv_list(definition, validate_parameter_values(definition, values, Sandbox()))


def test_all_run_action_definitions_are_valid_and_capability_backed():
    assert len({item.action_id for item in ACTIONS}) == len(ACTIONS)
    for item in ACTIONS:
        validate_action_definition(item)
        assert item.satisfies_capability_ids


def test_quickstart_capability_mapping_and_page_surface_notes_are_explicit():
    expected_quickstart_capabilities = {
        "quickstart:A2": "runs.fixture",
        "quickstart:A3": "runs.collect",
        "quickstart:A4": "runs.verify",
        "quickstart:A5": "runs.verify",
        "quickstart:A6": "runs.inspect",
        "quickstart:A8": "runs.collect",
        "quickstart:A9": "runs.compare",
        "quickstart:A10": "runs.export",
        "quickstart:A11": "runs.bundle_create",
        "quickstart:A12": "runs.verify",
    }
    for capability_id, action_id in expected_quickstart_capabilities.items():
        assert capability_id in CAPABILITIES
        assert action_id in {item.action_id for item in ACTIONS}
    assert "quickstart:A1" in CAPABILITIES  # Home page environment surface.
    assert "quickstart:A7" in CAPABILITIES  # Runs page serving/switch-run surface.
    assert "cli:tools.ffn_observatory:serve" in CAPABILITIES
    assert "http:GET /api/comparisons/prompt" in CAPABILITIES
    assert "script:observe_prompt.sh" in CAPABILITIES
    assert "script:serve_demo.sh" in CAPABILITIES
    assert "cli:tools.ffn_observatory.measure_resources:child" in CAPABILITIES


def test_action_capability_ids_and_flags_match_coverage_exactly():
    for item in ACTIONS:
        action_flag_set = {parameter.cli_flag for parameter in item.parameters if parameter.cli_flag}
        for capability_id in item.satisfies_capability_ids:
            assert capability_id in CAPABILITIES, f"{item.action_id}: unknown capability {capability_id}"
            capability = CAPABILITIES[capability_id]
            if capability.get("kind") != "cli_entry_point":
                continue
            capability_flags = {
                flag
                for parameter in capability.get("parameters", [])
                for flag in parameter.get("flags", [])
            }
            assert action_flag_set == capability_flags, (
                f"{item.action_id} flags {sorted(action_flag_set)} do not equal "
                f"{capability_id} flags {sorted(capability_flags)}"
            )


def test_fixture_argv():
    assert argv("runs.fixture", {"output_directory": "fixture"}) == [
        "-m", "tools.ffn_observatory.quickstart_fixture", "--output-directory=/repo/build/fixture",
    ]


def test_collect_argv():
    assert argv("runs.collect", {
        "adapter": "stage3-sequence", "config": "config.json", "checkpoint": "state.pt",
        "input": "records.jsonl", "output": "run-a", "device": "cpu", "epsilon": 0.0,
        "batch_size": 8, "input_provenance": "provenance.json",
    }) == [
        "-m", "tools.ffn_observatory", "collect", "--adapter=stage3-sequence", "--config=/repo/config.json",
        "--checkpoint=/repo/state.pt", "--input=/repo/records.jsonl", "--output=/repo/build/run-a",
        "--device=cpu", "--epsilon=0.0", "--batch-size=8", "--pad-token-id=0",
        "--input-provenance=/repo/provenance.json",
    ]


def test_inspect_verify_compare_and_export_argv():
    assert argv("runs.inspect", {"run": "run-a", "bank": "layer:0", "limit": 32}) == [
        "-m", "tools.ffn_observatory", "inspect", "--run=/repo/build/run-a", "--bank=layer:0", "--limit=32",
    ]
    assert argv("runs.verify", {"run": "run-a"}) == [
        "-m", "tools.ffn_observatory", "verify", "--run=/repo/build/run-a",
    ]
    assert argv("runs.compare", {"left": "run-a", "right": "run-b"}) == [
        "-m", "tools.ffn_observatory", "compare", "--left=/repo/build/run-a", "--right=/repo/build/run-b",
    ]
    assert argv("runs.export", {"run": "run-a", "format": "csv", "output": "neurons.csv"}) == [
        "-m", "tools.ffn_observatory", "export", "--run=/repo/build/run-a", "--format=csv",
        "--output=/repo/build/neurons.csv",
    ]


@pytest.mark.parametrize("action_id, values, expected", [
    ("runs.bundle_create", {"run": "run-a", "output": "a.zip"},
     ["-m", "tools.ffn_observatory", "bundle", "create", "--run=/repo/build/run-a", "--output=/repo/build/a.zip"]),
    ("runs.bundle_validate", {"bundle": "a.zip"},
     ["-m", "tools.ffn_observatory", "bundle", "validate", "--bundle=/repo/a.zip"]),
    ("runs.bundle_unpack", {"bundle": "a.zip", "destination": "unpacked"},
     ["-m", "tools.ffn_observatory", "bundle", "unpack", "--bundle=/repo/a.zip", "--destination=/repo/build/unpacked"]),
    ("runs.bundle_export", {"spec": "spec.json", "output": "a.zip", "portable": True,
                             "allow_checkpoints": True, "allow_raw_text": True, "explicit_inclusion": "include.json"},
     ["-m", "tools.ffn_observatory", "bundle", "export", "--spec=/repo/spec.json", "--output=/repo/build/a.zip",
      "--portable", "--allow-checkpoints", "--allow-raw-text", "--explicit-inclusion=/repo/include.json"]),
    ("runs.bundle_inspect", {"input": "a.zip"},
     ["-m", "tools.ffn_observatory", "bundle", "inspect", "--input=/repo/a.zip"]),
])
def test_bundle_action_argv(action_id, values, expected):
    assert argv(action_id, values) == expected


def test_prepare_chat_input_argv():
    assert argv("runs.prepare_chat_input", {
        "conversations": "chat.jsonl", "tokenizer": "tokenizer.model", "max_seq_len": 128,
        "overlong": "cut-to-training-window", "output": "prepared.jsonl",
    }) == [
        "-m", "tools.ffn_observatory.prepare_stage3_chat_input", "--conversations=/repo/chat.jsonl",
        "--tokenizer=/repo/tokenizer.model", "--max-seq-len=128", "--overlong=cut-to-training-window",
        "--output=/repo/build/prepared.jsonl",
    ]


def test_checkpoint_validation_argv():
    assert argv("runs.validate_checkpoint", {
        "config": "config.json", "checkpoint": "state.pt", "input": "records.jsonl", "run": "run-a",
        "device": "cpu", "other_run": "run-b",
    }) == [
        "-m", "tools.ffn_observatory.validate_trained_checkpoint", "--config=/repo/config.json",
        "--checkpoint=/repo/state.pt", "--input=/repo/records.jsonl", "--run=/repo/build/run-a",
        "--device=cpu", "--other-run=/repo/build/run-b",
    ]


def test_resource_measurement_argv():
    assert argv("runs.measure_resources", {
        "config": "config.json", "checkpoint": "state.pt", "input": "records.jsonl",
        "input_provenance": "provenance.json", "work_directory": "measure-work", "repetitions": 5,
        "batch_size": 8, "devices": "cpu", "output_json": "report.json", "output_markdown": "report.md",
    }) == [
        "-m", "tools.ffn_observatory.measure_resources", "measure", "--config=/repo/config.json",
        "--checkpoint=/repo/state.pt", "--input=/repo/records.jsonl", "--input-provenance=/repo/provenance.json",
        "--work-directory=/repo/build/measure-work", "--repetitions=5", "--batch-size=8", "--devices=cpu",
        "--output-json=/repo/build/report.json", "--output-markdown=/repo/build/report.md",
    ]


def test_prompt_observation_argv_preserves_positional_prompt():
    definition = action("runs.observe_prompt")
    assert build_argv_list(definition, validate_parameter_values(definition, {
        "prompt": "What is 2 + 2?", "checkpoint": "model.pt", "config": "config.json", "out": "prompt-run",
    }, Sandbox())) == [
        "-m", "tools.observe_prompt", "--checkpoint=/repo/model.pt", "--config=/repo/config.json",
        "--port=8000", "--out=/repo/build/prompt-run", "What is 2 + 2?",
    ]


def test_dash_prefixed_prompt_is_rejected_before_argparse_can_misread_it():
    definition = action("runs.observe_prompt")
    with pytest.raises(ValueError, match="may not start with '-' "):
        validate_parameter_values(definition, {"prompt": "-leading prompt"}, Sandbox())
