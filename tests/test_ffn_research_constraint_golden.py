"""Independent checks for the R61 constrained-token interchange vectors."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import pytest

from tools.ffn_observatory.research.constraint_golden import (
    build_default_bundle,
    export_constraint_golden_vectors,
    vector_fingerprint,
    write_bundle,
)

ROOT = Path(__file__).resolve().parents[1]
GOLDEN = ROOT / "golden" / "stage3_constraint" / "constraint_golden_v1.json"
TOKENIZER = ROOT / "datasets" / "stage3_tok_v1" / "tok_v1.model"


def _independent_step(case: dict) -> tuple[list[int], str, bool]:
    """Reproduce R25's prefix rule without importing its implementation."""
    allowed_numbers = set(re.findall(r"[0-9]+", case["prompt"])) | set(case["constants"])
    prefix = case["numeric_prefix"]
    allowed_ids = []
    for token_id_text, token_text in case["pieces"].items():
        candidate_prefix = prefix
        valid = True
        if token_text == "</calc>":
            valid = not candidate_prefix or candidate_prefix in allowed_numbers
            candidate_prefix = ""
        else:
            for character in token_text:
                if character in "0123456789":
                    candidate_prefix += character
                    if not any(number.startswith(candidate_prefix) for number in allowed_numbers):
                        valid = False
                        break
                elif character in "+-*/%() " and (not candidate_prefix or candidate_prefix in allowed_numbers):
                    candidate_prefix = ""
                else:
                    valid = False
                    break
        if valid:
            allowed_ids.append(int(token_id_text))
    allowed_ids.sort()
    fallback = not allowed_ids
    chosen = case["transition_token_id"]
    if not fallback and chosen not in allowed_ids:
        # Each committed case places its expected selected token first via a score preference.
        chosen = allowed_ids[0]
    text = case["pieces"][str(chosen)]
    next_prefix = prefix
    valid_transition = True
    if text == "</calc>":
        valid_transition = not next_prefix or next_prefix in allowed_numbers
        if valid_transition:
            next_prefix = ""
    else:
        for character in text:
            if character in "0123456789":
                trial = next_prefix + character
                if not any(number.startswith(trial) for number in allowed_numbers):
                    valid_transition = False
                    break
                next_prefix = trial
            elif character in "+-*/%() " and (not next_prefix or next_prefix in allowed_numbers):
                next_prefix = ""
            else:
                valid_transition = False
                break
    return allowed_ids, next_prefix, not fallback and valid_transition


def test_exported_vectors_match_independent_host_int_reference() -> None:
    bundle = json.loads(GOLDEN.read_text())
    assert bundle["schema"] == "stage3-constraint-golden-v1"
    assert bundle["result_label"] == "[host-int]"
    assert bundle["fingerprint_sha256"] == vector_fingerprint(
        {key: value for key, value in bundle.items() if key != "fingerprint_sha256"}
    )
    cases = {case["case_id"]: case for case in bundle["cases"]}
    vectors = {vector["case_id"]: vector for vector in bundle["vectors"]}
    assert cases.keys() == vectors.keys()
    for case_id, case in cases.items():
        expected_allowed, expected_prefix, expected_valid = _independent_step(case)
        vector = vectors[case_id]
        source_numbers = sorted(set(re.findall(r"[0-9]+", case["prompt"])))
        constant_numbers = sorted(set(case["constants"]))
        assert vector["prompt_numbers_S"] == source_numbers
        assert vector["constants_C"] == constant_numbers
        assert vector["allowed_numbers_union"] == sorted(set(source_numbers) | set(constant_numbers))
        assert vector["allowed_token_ids"] == expected_allowed
        assert vector["chosen_token_id"] == case["transition_token_id"]
        assert vector["next_numeric_prefix"] == expected_prefix
        assert vector["transition_valid"] is expected_valid
        assert vector["outcome"] == ("constrained" if expected_valid else "fallback_unconstrained")
    assert vectors["prefix-collision-905"]["allowed_token_ids"] == [982]
    assert vectors["negative-sign"]["outcome"] == "constrained"
    assert vectors["invalid-prefix-fallback"]["allowed_token_ids"] == []
    assert vectors["invalid-prefix-fallback"]["next_numeric_prefix"] == "8"


def test_fingerprint_changes_when_vector_content_changes() -> None:
    bundle = build_default_bundle(TOKENIZER)
    original = {key: value for key, value in bundle.items() if key != "fingerprint_sha256"}
    changed = json.loads(json.dumps(original))
    changed["vectors"][0]["next_numeric_prefix"] = "content-change"
    assert vector_fingerprint(original) != vector_fingerprint(changed)


def test_bundle_writer_publishes_a_verified_artifact_without_temp_files(tmp_path: Path) -> None:
    bundle = build_default_bundle(TOKENIZER)
    destination = tmp_path / "nested" / "vectors.json"
    write_bundle(destination, bundle)
    saved = json.loads(destination.read_text())
    assert saved["fingerprint_sha256"] == bundle["fingerprint_sha256"]
    assert list(destination.parent.iterdir()) == [destination]


def test_null_position_and_real_zero_position_remain_distinct() -> None:
    bundle = json.loads(GOLDEN.read_text())
    vectors = {vector["case_id"]: vector for vector in bundle["vectors"]}
    assert vectors["invalid-prefix-fallback"]["position"] is None
    assert vectors["real-zero-position"]["position"] == 0


def test_export_rejects_malformed_fingerprints_and_duplicate_case_ids() -> None:
    case = {"case_id": "one", "prompt": "0", "constants": [], "mode": "numbers",
            "numeric_prefix": "", "pieces": {0: "0"}, "transition_token_id": 0, "position": None}
    digest = hashlib.sha256(b"fixture").hexdigest()
    with pytest.raises(ValueError, match="lowercase SHA-256"):
        export_constraint_golden_vectors([case], grammar_sha256="0", tokenizer_sha256=digest,
                                         source_run_sha256=digest, constraint_source_sha256=digest)
    with pytest.raises(ValueError, match="duplicate case_id"):
        export_constraint_golden_vectors([case, case], grammar_sha256=digest, tokenizer_sha256=digest,
                                         source_run_sha256=digest, constraint_source_sha256=digest)
