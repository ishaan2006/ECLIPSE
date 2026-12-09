"""Safe dispatcher for approved small library-only research calls."""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Mapping, Sequence
from typing import Any

# Explicit function map: no caller-controlled imports or attribute lookup.
ALLOWLIST: dict[tuple[str, str], dict[str, type | tuple[type, ...]]] = {
    ("tools.ffn_observatory.research.attention_knockout", "knockout_source_scores"): {"scores": list, "source_mask": list, "all_masked_policy": str, "layer_index": (int, type(None)), "head_index": (int, type(None)), "query_index": (int, type(None))},
    ("tools.ffn_observatory.research.component_capture", "build_stage3_component_registry"): {"model": dict},
    ("tools.ffn_observatory.research.copy_head_scorer", "score_copy_heads"): {"embedding": list, "unembedding": list, "ov_matrices": list},
    ("tools.ffn_observatory.research.linear_probe", "run_linear_probe_with_controls"): {"features": list, "labels": list, "template_families": list, "seed": int, "number_of_held_out_families": int, "regularization_grid": list, "iterations": int, "learning_rate": (int, float), "development_row_fraction": (int, float)},
    ("tools.ffn_observatory.research.student_attention_capture", "run_student_once_and_capture"): {"model": dict, "token_ids": list, "attention_layer_index": int},
    ("tools.ffn_observatory.research.student_copy_weights", "effective_int8_weight"): {"layer": dict},
    ("tools.ffn_observatory.research.attention_view", "validate_head_identity"): {"head_ids": list, "head_count": int},
    ("tools.ffn_observatory.research.attention_view", "source_key_sets_for_digit_queries"): {"alignment": dict, "expression_digit_query_positions": list, "prompt_digit_key_positions": list},
    ("tools.ffn_observatory.research.branch_alignment", "align_branches"): {"branch_a": dict, "branch_b": dict, "frozen_shifts_a": dict, "frozen_shifts_b": dict, "buffer_keys": (list, type(None))},
    ("tools.ffn_observatory.research.calibration", "evaluate_margins"): {"rows": list, "reliability_bin_count": int},
    ("tools.ffn_observatory.research.class_migration", "class_migration_table"): {"baseline": list, "candidate": list, "taxonomy_version": str, "baseline_taxonomy_version": str, "candidate_taxonomy_version": str, "taxonomy": list},
    ("tools.ffn_observatory.research.copy_inspector", "inspect_copy_operator"): {"gate_logits": (list, type(None)), "context_token_ids": list, "vocabulary_size": int, "multiplier": (int, float), "observed_logits_with_copy": (list, type(None)), "observed_logits_without_copy": (list, type(None))},
    ("tools.ffn_observatory.research.probe_features", "validate_probe_row"): {"row": dict, "row_number": int},
    ("tools.ffn_observatory.research.probe_features", "control_not_above_chance_by_two_standard_errors"): {"report": dict},
    ("tools.ffn_observatory.research.probe_audit", "audit_candidate_against_reference"): {"candidate_rows": list, "reference_rows": list, "reference_label": str, "threshold_points": (int, float), "role": str, "output_role": (str, type(None)), "bootstrap_resamples": int, "bootstrap_seed": int, "confidence_percent": (int, float)},
    ("tools.ffn_observatory.research.student_probe_tokens", "check_layout_against_texts"): {"layout": dict, "user_text": str},
    ("tools.ffn_observatory.research.student_probe_tokens", "expression_digit_queries"): {"layout": dict},

    ("tools.ffn_observatory.adapters.stage3_integer", "build_topology"): {"layers": int, "experts": int, "hidden_units": int, "model_fingerprint": str},
    ("tools.ffn_observatory.adapters.stage3_integer", "stage_descriptors"): {},
    ("tools.ffn_observatory.adapters.stage3_integer", "capability_summary"): {},
    ("tools.ffn_observatory.adapters.stage3_integer", "validate_stage_trace"): {"stages": list},
    ("tools.ffn_observatory.research.activation_patching", "attention_head_contributions"): {"layer": dict, "values": list},
    ("tools.ffn_observatory.research.allowed_set_stepper", "inspect_step"): {"prompt": str, "constants": list, "state": list, "pieces": dict, "raw_scores": list, "position": (int, type(None)), "row_id": (str, type(None)), "decode_mode": str, "parser_state": (str, type(None))},
    ("tools.ffn_observatory.research.allowed_set_stepper", "worked_example_traces"): {},
    ("tools.ffn_observatory.research.ambiguity_flagger", "flag_row_ambiguity"): {"row": dict, "declared_constants": list},
    ("tools.ffn_observatory.research.ambiguity_flagger", "flag_rows_ambiguity"): {"rows": list, "declared_constants": list},
    ("tools.ffn_observatory.research.branch_tree", "build_branch_tree"): {"manifests": list},
    ("tools.ffn_observatory.research.classify", "parse_expression_tree"): {"expression": str},
    ("tools.ffn_observatory.research.classify", "classify_expression_pair"): {"gold": (str, type(None)), "produced": str, "override": (dict, type(None))},
    ("tools.ffn_observatory.research.constrained_decoding", "token_allowed"): {"state": list, "token_text": str, "allowed": list},
    ("tools.ffn_observatory.research.constrained_decoding", "prompt_numbers"): {"prompt_text": str},
    ("tools.ffn_observatory.research.constrained_decoding", "allowed_numbers"): {"prompt_text": str, "constants": list},
    ("tools.ffn_observatory.research.copy_alignment", "digit_runs"): {"text": str},
    ("tools.ffn_observatory.research.copy_alignment", "align_expression_digits"): {"expression": str, "prompt_text": str, "declared_constants": list},
    ("tools.ffn_observatory.research.decode_mode_matrix", "build_decode_mode_matrix"): {"records": list, "expected_row_ids": list, "modes": list},
    ("tools.ffn_observatory.research.failure_browser", "character_diff"): {"gold": str, "produced": str},
    ("tools.ffn_observatory.research.failure_browser", "token_diff"): {"gold_ids": list, "produced_ids": list, "piece_text": dict},
    ("tools.ffn_observatory.research.failure_browser", "browse_page"): {"rows": list, "page": int, "page_size": int},
    ("tools.ffn_observatory.research.integer_parity", "load_stage_plan"): {"plan": dict},
    ("tools.ffn_observatory.research.integer_parity", "compare_stage_traces"): {"stage_plan": dict, "qat_records": list, "integer_records": list},
    ("tools.ffn_observatory.research.integer_parity", "compare_outputs"): {"qat_rows": list, "integer_rows": list},
    ("tools.ffn_observatory.research.integer_parity", "provenance_problems"): {"provenance": (dict, type(None)), "runner_kind": str, "execution_path": str},
    ("tools.ffn_observatory.research.monitor_probe", "aggregate_probe"): {"rows": list},
    ("tools.ffn_observatory.research.monitor_probe", "overfit_trip"): {"selection_delta_points": (int, float, type(None)), "probe_delta_points": (int, float, type(None))},
    ("tools.ffn_observatory.research.oracle_copy", "extract_calc_expression"): {"text": str},
    ("tools.ffn_observatory.research.oracle_copy", "numeric_literal_spans"): {"expression": str},
    ("tools.ffn_observatory.research.oracle_copy", "oracle_expression"): {"produced": str, "gold": (str, type(None))},
    ("tools.ffn_observatory.research.oracle_copy", "oracle_verdict"): {"gold": str, "produced": str, "gold_result": str},
    ("tools.ffn_observatory.research.probe_split", "normalize_prompt"): {"text": str},
    ("tools.ffn_observatory.research.probe_split", "prompt_hash"): {"text": str},
    ("tools.ffn_observatory.research.probe_split", "actual_digit_length"): {"expression": str},
    ("tools.ffn_observatory.research.probe_split", "evaluator_verified_row"): {"row": dict},
    ("tools.ffn_observatory.research.probe_split", "user_prompt_text"): {"row": dict},
    ("tools.ffn_observatory.research.probe_split", "all_user_turn_hashes"): {"row": dict},
    ("tools.ffn_observatory.research.single_digit_probes", "enumerate_single_digit_probe_pairs"): {"base_expression": str, "phrasing_index": int},
    ("tools.ffn_observatory.research.tokenization_parity", "compare_token_sequences"): {"training_token_ids": list, "runtime_token_ids": list},
    ("tools.ffn_observatory.research.tokenization_parity", "tokenizer_fingerprint_sha256"): {"processor": dict},
    ("tools.ffn_observatory.research.tokenization_parity", "classify_differences"): {"training_token_ids": list, "runtime_records": list, "training_loss_mask": list},
}


def _validate_json_value(value: Any, path: str = "arguments") -> None:
    if value is None or isinstance(value, (str, bool, int)):
        if isinstance(value, str) and ("eclipse_private" in value.split("/") or ".." in value.split("/") or value.startswith(("/", "~"))):
            raise ValueError(f"{path} contains a forbidden path component")
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{path} contains a non-finite number")
        return
    if isinstance(value, list):
        for index, item in enumerate(value):
            _validate_json_value(item, f"{path}[{index}]")
        return
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str) or key.startswith("__") or "__" in key:
                raise ValueError(f"{path} contains an invalid object key")
            _validate_json_value(item, f"{path}.{key}")
        return
    raise ValueError(f"{path} contains unsupported JSON value {type(value).__name__}")


def call_library_function(module_name: str, function_name: str, arguments: Mapping[str, Any]) -> Any:
    key = (module_name, function_name)
    if key not in ALLOWLIST:
        raise ValueError("module/function pair is not allowlisted")
    if not isinstance(arguments, Mapping):
        raise TypeError("arguments must be a JSON object")
    if module_name.startswith(".") or ".." in module_name.split(".") or "__" in module_name or "__" in function_name:
        raise ValueError("module and function names may not contain private or traversal components")
    schema = ALLOWLIST[key]
    unknown = set(arguments) - set(schema)
    if unknown:
        raise ValueError(f"unknown argument(s): {sorted(unknown)}")
    missing = set(schema) - set(arguments)
    if missing:
        raise ValueError(f"missing argument(s): {sorted(missing)}")
    for name, expected_type in schema.items():
        value = arguments[name]
        if expected_type is int:
            valid = isinstance(value, int) and not isinstance(value, bool)
        elif isinstance(expected_type, tuple):
            valid = any(type(value) is item for item in expected_type)
        else:
            valid = isinstance(value, expected_type)
        if not valid:
            raise ValueError(f"argument {name!r} must be {expected_type}")
        _validate_json_value(value, f"arguments.{name}")
    from importlib import import_module

    module = import_module(module_name)
    function = getattr(module, function_name)
    return function(**arguments)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--module", required=True)
    parser.add_argument("--function", required=True)
    parser.add_argument("--arguments-json", required=True)
    arguments = parser.parse_args(argv)
    try:
        parsed_arguments = json.loads(arguments.arguments_json)
        result = call_library_function(arguments.module, arguments.function, parsed_arguments)
        print(json.dumps(result, default=_json_default, sort_keys=True))
        return 0
    except (ValueError, TypeError, ImportError, AttributeError) as error:
        print(str(error), file=sys.stderr)
        return 2


def _json_default(value: Any) -> Any:
    if hasattr(value, "__dataclass_fields__"):
        from dataclasses import asdict
        return asdict(value)
    if hasattr(value, "tolist"):
        return value.tolist()
    if hasattr(value, "__dict__"):
        return vars(value)
    raise TypeError(f"result {type(value).__name__} is not JSON serializable")


if __name__ == "__main__":
    raise SystemExit(main())
