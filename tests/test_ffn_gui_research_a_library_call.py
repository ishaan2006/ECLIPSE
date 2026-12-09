from __future__ import annotations

import json
import subprocess
import sys

import pytest

from tools.ffn_observatory.gui.runners.library_call import call_library_function


def test_library_call_returns_real_output_for_each_allowlisted_module_family() -> None:
    cases = [
        ("tools.ffn_observatory.adapters.stage3_integer", "capability_summary", {}),
        ("tools.ffn_observatory.research.allowed_set_stepper", "worked_example_traces", {}),
        ("tools.ffn_observatory.research.ambiguity_flagger", "flag_row_ambiguity", {"row": {"row_id": "r1", "prompt": "What is 2 + 2?", "expression": "2 + 2"}, "declared_constants": []}),
        ("tools.ffn_observatory.research.branch_tree", "build_branch_tree", {"manifests": []}),
        ("tools.ffn_observatory.research.classify", "parse_expression_tree", {"expression": "2 + 2"}),
        ("tools.ffn_observatory.research.constrained_decoding", "prompt_numbers", {"prompt_text": "What is 2 + 2?"}),
        ("tools.ffn_observatory.research.copy_alignment", "digit_runs", {"text": "value 123"}),
        ("tools.ffn_observatory.research.decode_mode_matrix", "build_decode_mode_matrix", {"records": [], "expected_row_ids": [], "modes": ["no_injection"]}),
        ("tools.ffn_observatory.research.failure_browser", "browse_page", {"rows": [], "page": 1, "page_size": 10}),
        ("tools.ffn_observatory.research.integer_parity", "load_stage_plan", {"plan": {"schema": "ffn_stage_plan_v1", "stages": [{"stage_name": "input", "op_name": "identity", "comparison": "exact_integer"}]}}),
        ("tools.ffn_observatory.research.monitor_probe", "overfit_trip", {"selection_delta_points": 0.0, "probe_delta_points": 0.0}),
        ("tools.ffn_observatory.research.oracle_copy", "extract_calc_expression", {"text": "<calc>2 + 2</calc>"}),
        ("tools.ffn_observatory.research.probe_split", "normalize_prompt", {"text": "  hi   there  "}),
        ("tools.ffn_observatory.research.single_digit_probes", "enumerate_single_digit_probe_pairs", {"base_expression": "2 + 2", "phrasing_index": 0}),
        ("tools.ffn_observatory.research.tokenization_parity", "compare_token_sequences", {"training_token_ids": [1, 2], "runtime_token_ids": [1, 2]}),
    ]
    for module_name, function_name, arguments in cases:
        result = call_library_function(module_name, function_name, arguments)
        assert result is not None


def test_library_call_rejects_unlisted_modules_functions_and_private_names() -> None:
    with pytest.raises(ValueError, match="not allowlisted"):
        call_library_function("os", "system", {"command": "echo unsafe"})
    with pytest.raises(ValueError, match="not allowlisted"):
        call_library_function("tools.ffn_observatory.research.oracle_copy", "__dict__", {})
    with pytest.raises(ValueError, match="not allowlisted"):
        call_library_function("tools.ffn_observatory.research..oracle_copy", "extract_calc_expression", {"text": "x"})


@pytest.mark.parametrize("value", ["../secret.json", "eclipse_private/calculator.rom", "/etc/passwd", "~/private/file"])
def test_library_call_rejects_path_traversal_and_private_path_values(value: str) -> None:
    with pytest.raises(ValueError, match="forbidden path component"):
        call_library_function("tools.ffn_observatory.research.oracle_copy", "extract_calc_expression", {"text": value})


def test_library_call_rejects_argument_shape_mismatch_before_call() -> None:
    with pytest.raises(ValueError, match="must be"):
        call_library_function("tools.ffn_observatory.research.oracle_copy", "extract_calc_expression", {"text": ["wrong"]})


def test_library_call_cli_prints_machine_readable_result_and_exit_two_on_error() -> None:
    base = [sys.executable, "-m", "tools.ffn_observatory.gui.runners.library_call"]
    success = subprocess.run(base + [
        "--module", "tools.ffn_observatory.research.probe_split",
        "--function", "normalize_prompt",
        "--arguments-json", json.dumps({"text": " hi  there "}),
    ], capture_output=True, text=True, check=False)
    assert success.returncode == 0
    assert json.loads(success.stdout) == "hi there"
    failed = subprocess.run(base + [
        "--module", "os", "--function", "system", "--arguments-json", "{}",
    ], capture_output=True, text=True, check=False)
    assert failed.returncode == 2
    assert "not allowlisted" in failed.stderr
