"""P5-T01.2.2: Stage 2 golden vectors (golden/stage2/manifest.json) are consistent with the IR and reproduced by the
integer reference on the first positions."""

import json
from pathlib import Path

import numpy as np
import pytest

from reference.fnv1a_32 import fnv1a_32
from reference.stage2_ternary_llama_reference import load_stage2_integer_llama_from_eclipse_ir

REPOSITORY_ROOT = Path(__file__).resolve().parent.parent
GOLDEN_MANIFEST = REPOSITORY_ROOT / "golden/stage2/manifest.json"
IR_DIRECTORY = REPOSITORY_ROOT / "build/P5-T01.1"
VOCABULARY_SIZE = 1024

pytestmark = pytest.mark.skipif(not GOLDEN_MANIFEST.exists() or not (IR_DIRECTORY / "manifest.json").exists(),
                                reason="golden vectors or P5-T01.1 IR not built")


def _load_manifest():
    return json.loads(GOLDEN_MANIFEST.read_text())


def test_golden_manifest_has_32_tokens_and_hashes_and_matches_ir_hashes():
    manifest = _load_manifest()
    build_manifest = json.loads((IR_DIRECTORY / "manifest.json").read_text())
    assert len(manifest["golden_token_ids"]) == 32 == len(manifest["golden_logits_fnv1a32_per_position"])
    assert all(0 <= token < VOCABULARY_SIZE for token in manifest["golden_token_ids"])
    assert manifest["ir_blob_sha256"] == build_manifest["ir_blob_sha256"]
    assert manifest["ir_json_sha256"] == build_manifest["ir_json_sha256"]


def test_integer_reference_reproduces_first_four_golden_steps_bit_exactly():
    manifest = _load_manifest()
    model = load_stage2_integer_llama_from_eclipse_ir(IR_DIRECTORY / "stage2_ternary_g128_student.eclipse.json",
                                                      IR_DIRECTORY / "stage2_ternary_g128_student.eclipse.bin",
                                                      maximum_positions=manifest["maximum_positions"])
    token = manifest["beginning_of_sequence_token_id"]
    for position in range(4):
        logits_q16 = model.forward(token, position)
        assert fnv1a_32(logits_q16.astype("<i4").tobytes()) == manifest["golden_logits_fnv1a32_per_position"][position]
        token = int(np.argmax(logits_q16))
        assert token == manifest["golden_token_ids"][position]


def test_quality_summary_matches_the_token_lists():
    manifest = _load_manifest()
    agreeing = sum(a == b for a, b in zip(manifest["golden_token_ids"], manifest["float_student_token_ids"]))
    assert manifest["integer_vs_float_student"]["agreeing_positions_free_running"] == agreeing
