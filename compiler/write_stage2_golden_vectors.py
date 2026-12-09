"""P5-T01.2.2: golden vectors for the Stage 2 student and its quality against the float student. Host only.

Writes golden/stage2/manifest.json. Every token and logit hash comes from reference/stage2_ternary_llama_reference.py.
Three models are compared on the same 32 greedy steps from BOS:
  float student        the checkpoint, ternary layers as codes times float group scales (what training computes)
  dequantized IR       the IR weights read back (codes times Q8.8 scales; integer-form embedding and norms), in float
  integer reference    the calculator's arithmetic (reference/stage2_ternary_llama_reference.py)
The first two isolate the cost of the scale format and of the integer forms; the third adds the integer arithmetic.
Quality is reported two ways: free-running greedy agreement, and teacher-forced agreement (the integer model is fed
the float student's tokens, so one early mismatch does not hide the rest).
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from compiler.export_ternary_student_into_eclipse_ir import (
    build_eval_model,
    dequantize_ir_layer_to_float64,
    float_scale_ternary_weights_by_state_key,
    float_weights_for_student,
    load_student_checkpoint,
    read_integer_form_tensors_as_state_dict_arrays,
    ternary_linear_state_dict_keys,
)
from reference.fnv1a_32 import fnv1a_32
from reference.stage2_ternary_llama_reference import (
    BEGINNING_OF_SEQUENCE_TOKEN_ID,
    load_stage2_integer_llama_from_eclipse_ir,
)
from reference.validate_eclipse_ir import load_validated_eclipse_ir

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT_PATH = REPOSITORY_ROOT / "build/E016/none/student.pt"
IR_DIRECTORY = REPOSITORY_ROOT / "build/P5-T01.1"
IR_JSON_PATH = IR_DIRECTORY / "stage2_ternary_g128_student.eclipse.json"
IR_BLOB_PATH = IR_DIRECTORY / "stage2_ternary_g128_student.eclipse.bin"
GOLDEN_DIRECTORY = REPOSITORY_ROOT / "golden/stage2"
NUMBER_OF_GOLDEN_STEPS = 32
MAXIMUM_POSITIONS = 128
INT32_MAXIMUM = (1 << 31) - 1


def run_float_model_greedy(model, number_of_steps: int) -> tuple[list[int], list[np.ndarray]]:
    sequence, produced, logits_per_step = [BEGINNING_OF_SEQUENCE_TOKEN_ID], [], []
    with torch.no_grad():
        for _ in range(number_of_steps):
            logits = model(torch.tensor([sequence]))[0, -1].double().numpy()
            token = int(np.argmax(logits))  # first maximum wins, as in the integer reference
            produced.append(token)
            logits_per_step.append(logits)
            sequence.append(token)
    return produced, logits_per_step


def run_integer_model_greedy(model, number_of_steps: int) -> tuple[list[int], list[int]]:
    token, produced, logit_hashes = BEGINNING_OF_SEQUENCE_TOKEN_ID, [], []
    for position in range(number_of_steps):
        logits_q16 = model.forward(token, position)
        if np.abs(logits_q16).max() > INT32_MAXIMUM:
            raise ValueError(f"logits at position {position} exceed int32: the hash format would be wrong")
        logit_hashes.append(fnv1a_32(logits_q16.astype("<i4").tobytes()))
        token = int(np.argmax(logits_q16))
        produced.append(token)
    return produced, logit_hashes


def teacher_forced_argmax_agreement(model, float_student_tokens: list[int]) -> int:
    """Feeds the float student's tokens to the integer model; counts positions where both pick the same next token."""
    agreeing_positions = 0
    previous_token = BEGINNING_OF_SEQUENCE_TOKEN_ID
    for position, next_token in enumerate(float_student_tokens):
        integer_next_token = int(np.argmax(model.forward(previous_token, position)))
        agreeing_positions += integer_next_token == next_token
        previous_token = next_token
    return agreeing_positions


def leading_identical_tokens(first: list[int], second: list[int]) -> int:
    count = 0
    for first_token, second_token in zip(first, second):
        if first_token != second_token:
            break
        count += 1
    return count


def build_dequantized_ir_float_model(checkpoint: dict, metadata: dict, blob: bytes):
    ternary_weights = {}
    number_of_layers = checkpoint["model_arguments"]["n_layers"]
    layers_by_name = {layer["layer_name"]: layer for layer in metadata["layers"]}
    for layer_index in range(number_of_layers):
        for layer_name, state_key in ternary_linear_state_dict_keys(layer_index):
            ternary_weights[state_key] = dequantize_ir_layer_to_float64(blob, layers_by_name[layer_name])
    integer_form_arrays = read_integer_form_tensors_as_state_dict_arrays(metadata, blob, number_of_layers)
    return build_eval_model(checkpoint, {**ternary_weights, **integer_form_arrays})


def build_float_student_model(checkpoint: dict):
    named_float_weights = float_weights_for_student(checkpoint)
    weights_by_key = float_scale_ternary_weights_by_state_key(named_float_weights, checkpoint["model_arguments"]["n_layers"])
    return build_eval_model(checkpoint, weights_by_key)


def write_golden_vectors(output_directory: Path) -> dict:
    checkpoint = load_student_checkpoint(CHECKPOINT_PATH)
    metadata, blob = load_validated_eclipse_ir(IR_JSON_PATH, IR_BLOB_PATH)
    build_manifest = json.loads((IR_DIRECTORY / "manifest.json").read_text())

    float_student = build_float_student_model(checkpoint)
    float_student_tokens, _ = run_float_model_greedy(float_student, NUMBER_OF_GOLDEN_STEPS)
    dequantized_model = build_dequantized_ir_float_model(checkpoint, metadata, blob)
    dequantized_tokens, _ = run_float_model_greedy(dequantized_model, NUMBER_OF_GOLDEN_STEPS)

    integer_model = load_stage2_integer_llama_from_eclipse_ir(IR_JSON_PATH, IR_BLOB_PATH, MAXIMUM_POSITIONS)
    integer_tokens, logit_hashes = run_integer_model_greedy(integer_model, NUMBER_OF_GOLDEN_STEPS)
    teacher_forced_agreement = teacher_forced_argmax_agreement(integer_model, float_student_tokens)

    manifest = {
        "model_name": build_manifest["model_name"],
        "ir_json_sha256": build_manifest["ir_json_sha256"],
        "ir_blob_sha256": build_manifest["ir_blob_sha256"],
        "source_checkpoint_sha256": build_manifest["source_checkpoint_sha256"],
        "beginning_of_sequence_token_id": BEGINNING_OF_SEQUENCE_TOKEN_ID,
        "number_of_steps": NUMBER_OF_GOLDEN_STEPS,
        "maximum_positions": MAXIMUM_POSITIONS,
        "golden_token_ids": integer_tokens,
        "golden_logits_fnv1a32_per_position": logit_hashes,
        "logit_hash_definition": "FNV-1a 32 over the int64 Q16 logits written as little-endian int32",
        "float_student_token_ids": float_student_tokens,
        "dequantized_ir_token_ids": dequantized_tokens,
        "integer_vs_float_student": {
            "identical_leading_tokens_free_running": leading_identical_tokens(integer_tokens, float_student_tokens),
            "agreeing_positions_free_running": sum(a == b for a, b in zip(integer_tokens, float_student_tokens)),
            "agreeing_positions_teacher_forced": teacher_forced_agreement,
        },
        "dequantized_ir_vs_float_student": {
            "identical_leading_tokens_free_running": leading_identical_tokens(dequantized_tokens, float_student_tokens),
            "agreeing_positions_free_running": sum(a == b for a, b in zip(dequantized_tokens, float_student_tokens)),
        },
        "measurement_label": "host-int (integer reference) and host-CPU (float models)",
    }
    output_directory.mkdir(parents=True, exist_ok=True)
    (output_directory / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output-directory", type=Path, default=GOLDEN_DIRECTORY)
    arguments = parser.parse_args()
    manifest = write_golden_vectors(arguments.output_directory)
    print(json.dumps({key: manifest[key] for key in ("integer_vs_float_student", "dequantized_ir_vs_float_student")},
                     indent=1))


if __name__ == "__main__":
    main()
