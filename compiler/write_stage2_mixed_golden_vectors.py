"""P4-T11.4.1 (regenerated for the E027 set in P4-T11.5.3): host-int golden of the mixed Stage 2 student (INT8 row-scale matrices, rest ternary LUT).

Writes golden/stage2_mix/manifest.json: 32 greedy token IDs from BOS and the FNV-1a 32 hash of the Q16 logits at
every position, the same format as golden/stage2 (the all-ternary student). The calculator must reproduce both.
Run from the repository root:
    .venv/bin/python compiler/write_stage2_mixed_golden_vectors.py
"""

import json
from pathlib import Path

import numpy as np

from reference.fnv1a_32 import fnv1a_32
from reference.stage2_ternary_llama_reference import load_stage2_mixed_integer_llama_from_eclipse_ir

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
IR_DIRECTORY = REPOSITORY_ROOT / "build/P5-T01.1"
IR_JSON_PATH = IR_DIRECTORY / "stage2_ternary_g128_student.eclipse.json"
IR_BLOB_PATH = IR_DIRECTORY / "stage2_ternary_g128_student.eclipse.bin"
SELECTION_PATH = REPOSITORY_ROOT / "experiments/E027_sector_budget_mix_selection/selection.json"  # P4-T11.5.3: E027 set
ALL_TERNARY_GOLDEN_PATH = REPOSITORY_ROOT / "golden/stage2/manifest.json"
GOLDEN_DIRECTORY = REPOSITORY_ROOT / "golden/stage2_mix"
BEGINNING_OF_SEQUENCE_TOKEN_ID = 1
NUMBER_OF_GOLDEN_STEPS = 32
MAXIMUM_POSITIONS = 128
EXPECTED_INT8_MATRIX_COUNT = 18  # E027 selection under the 42-sector limit
INT32_MAXIMUM = 2**31 - 1


def read_int8_matrix_names_from_selection(selection_path: Path) -> list[str]:
    names = json.loads(selection_path.read_text())["int8_matrices"]
    if len(names) != EXPECTED_INT8_MATRIX_COUNT or len(set(names)) != len(names):
        raise ValueError(f"selection must list {EXPECTED_INT8_MATRIX_COUNT} distinct matrices, got {len(names)}")
    return names


def run_integer_model_greedy_with_logit_hashes(model, number_of_steps: int) -> tuple[list[int], list[int]]:
    """DUPLICATE_OF: compiler/write_stage2_golden_vectors.py:run_integer_model_greedy (that module imports torch)."""
    token, produced, logit_hashes = BEGINNING_OF_SEQUENCE_TOKEN_ID, [], []
    for position in range(number_of_steps):
        logits_q16 = model.forward(token, position)
        if np.abs(logits_q16).max() > INT32_MAXIMUM:
            raise ValueError(f"logits at position {position} exceed int32: the hash format would be wrong")
        logit_hashes.append(fnv1a_32(logits_q16.astype("<i4").tobytes()))
        token = int(np.argmax(logits_q16))
        produced.append(token)
    return produced, logit_hashes


def main() -> None:
    int8_matrix_names = read_int8_matrix_names_from_selection(SELECTION_PATH)
    model = load_stage2_mixed_integer_llama_from_eclipse_ir(IR_JSON_PATH, IR_BLOB_PATH, int8_matrix_names,
                                                            MAXIMUM_POSITIONS)
    mixed_tokens, mixed_hashes = run_integer_model_greedy_with_logit_hashes(model, NUMBER_OF_GOLDEN_STEPS)
    all_ternary = json.loads(ALL_TERNARY_GOLDEN_PATH.read_text())
    build_manifest = json.loads((IR_DIRECTORY / "manifest.json").read_text())
    manifest = {
        "model_name": build_manifest["model_name"],
        "ir_json_sha256": build_manifest["ir_json_sha256"],
        "ir_blob_sha256": build_manifest["ir_blob_sha256"],
        "int8_matrix_names": int8_matrix_names,
        "beginning_of_sequence_token_id": BEGINNING_OF_SEQUENCE_TOKEN_ID,
        "number_of_steps": NUMBER_OF_GOLDEN_STEPS,
        "maximum_positions": MAXIMUM_POSITIONS,
        "golden_token_ids": mixed_tokens,
        "golden_logits_fnv1a32_per_position": mixed_hashes,
        "logit_hash_definition": "FNV-1a 32 over the int64 Q16 logits written as little-endian int32",
        "all_ternary_golden_token_ids": all_ternary["golden_token_ids"],
        "identical_leading_tokens_vs_all_ternary": next(
            (index for index, (a, b) in enumerate(zip(mixed_tokens, all_ternary["golden_token_ids"])) if a != b),
            NUMBER_OF_GOLDEN_STEPS),
        "measurement_label": "host-int (integer reference); INT8 codes precomputed from the IR with integer rounding",
    }
    GOLDEN_DIRECTORY.mkdir(parents=True, exist_ok=True)
    (GOLDEN_DIRECTORY / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    print(json.dumps({key: manifest[key] for key in ("golden_token_ids", "identical_leading_tokens_vs_all_ternary")}))


if __name__ == "__main__":
    main()
