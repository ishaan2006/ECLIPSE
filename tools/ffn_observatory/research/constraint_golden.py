"""R61 deterministic golden vectors for the R57 constrained-token stepper.

The vectors are a portable interchange format. They contain inputs and recorded
outputs from the existing host-int stepper; consumers should implement the
predicate independently when checking parity.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np

from reference.stage3_calc_constraint import (
    CALC_CLOSE_TOKEN_ID,
    CLOSE_BRACKET_TOKEN_ID,
    DIGIT_CHARACTER_BY_TOKEN_ID,
    EXPRESSION_TOKEN_IDS,
    MINUS_TOKEN_ID,
    OPEN_BRACKET_TOKEN_ID,
    PERCENT_TOKEN_ID,
    PLUS_TOKEN_ID,
    SLASH_TOKEN_ID,
    STAR_TOKEN_ID,
)
from tools.ffn_observatory.research.allowed_set_stepper import inspect_step

SCHEMA = "stage3-constraint-golden-v1"
_SHA256 = re.compile(r"^[0-9a-f]{64}$")


def canonical_json_bytes(value: object) -> bytes:
    """Encode JSON deterministically for hashes and committed artifacts."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_file(path: str | Path) -> str:
    return sha256_bytes(Path(path).read_bytes())


def vector_fingerprint(bundle_without_fingerprint: Mapping[str, object]) -> str:
    """Fingerprint all schema, metadata, cases and vector contents."""
    if "fingerprint_sha256" in bundle_without_fingerprint:
        raise ValueError("fingerprint input must not already contain fingerprint_sha256")
    return sha256_bytes(canonical_json_bytes(bundle_without_fingerprint))


def _validate_hash(name: str, value: str) -> None:
    if not isinstance(value, str) or not _SHA256.fullmatch(value):
        raise ValueError(f"{name} must be a lowercase SHA-256 hex digest")


def _validate_case(case: Mapping[str, object], index: int) -> tuple[dict, dict[int, str]]:
    prefix = f"cases[{index}]"
    case_id = case.get("case_id")
    prompt = case.get("prompt")
    constants = case.get("constants")
    numeric_prefix = case.get("numeric_prefix")
    mode = case.get("mode")
    pieces_input = case.get("pieces")
    transition_token_id = case.get("transition_token_id")
    position = case.get("position")
    if not isinstance(case_id, str) or not case_id:
        raise ValueError(f"{prefix}.case_id must be a non-empty string")
    if not isinstance(prompt, str):
        raise TypeError(f"{prefix}.prompt must be a string")
    if not isinstance(constants, list) or any(not isinstance(v, str) for v in constants):
        raise ValueError(f"{prefix}.constants must be a list of digit strings")
    if any(not value.isascii() or not value.isdigit() for value in constants):
        raise ValueError(f"{prefix}.constants must contain only ASCII digit strings")
    if not isinstance(numeric_prefix, str) or (numeric_prefix and not numeric_prefix.isascii()):
        raise ValueError(f"{prefix}.numeric_prefix must be an ASCII string")
    if mode not in ("numbers", "grammar", "grammar_once"):
        raise ValueError(f"{prefix}.mode must be numbers, grammar, or grammar_once")
    if not isinstance(pieces_input, Mapping) or not pieces_input:
        raise ValueError(f"{prefix}.pieces must be a non-empty token-ID-to-text mapping")
    pieces: dict[int, str] = {}
    for token, text in pieces_input.items():
        if isinstance(token, bool) or not isinstance(token, int) or token < 0:
            raise ValueError(f"{prefix}.pieces keys must be non-negative integer token IDs")
        if not isinstance(text, str):
            raise TypeError(f"{prefix}.pieces values must be strings")
        pieces[token] = text
    if isinstance(transition_token_id, bool) or not isinstance(transition_token_id, int):
        raise TypeError(f"{prefix}.transition_token_id must be an integer")
    if transition_token_id not in pieces:
        raise ValueError(f"{prefix}.transition_token_id must exist in pieces")
    if position is not None and (isinstance(position, bool) or not isinstance(position, int) or position < 0):
        raise ValueError(f"{prefix}.position must be null or a non-negative integer")
    normalized = {
        "case_id": case_id,
        "prompt": prompt,
        "constants": sorted(set(constants)),
        "mode": mode,
        "numeric_prefix": numeric_prefix,
        "pieces": {str(token): pieces[token] for token in sorted(pieces)},
        "transition_token_id": transition_token_id,
        "position": position,
    }
    return normalized, pieces


def export_constraint_golden_vectors(
    cases: Sequence[Mapping[str, object]],
    *,
    grammar_sha256: str,
    tokenizer_sha256: str,
    source_run_sha256: str,
    constraint_source_sha256: str,
    result_label: str = "[host-int]",
) -> dict:
    """Build a schema-versioned deterministic bundle for explicit R57 decision states."""
    for name, digest in (
        ("grammar_sha256", grammar_sha256),
        ("tokenizer_sha256", tokenizer_sha256),
        ("source_run_sha256", source_run_sha256),
        ("constraint_source_sha256", constraint_source_sha256),
    ):
        _validate_hash(name, digest)
    if result_label != "[host-int]":
        raise ValueError("R61 reference vectors must be labelled [host-int]")
    normalized_cases = []
    case_ids: set[str] = set()
    vectors = []
    for index, case in enumerate(cases):
        normalized, pieces = _validate_case(case, index)
        if normalized["case_id"] in case_ids:
            raise ValueError(f"duplicate case_id {normalized['case_id']!r}")
        case_ids.add(normalized["case_id"])
        normalized_cases.append(normalized)
        scores = np.zeros(max(pieces) + 1, dtype=np.float64)
        transition_token_id = normalized["transition_token_id"]
        scores[transition_token_id] = 1.0
        step = inspect_step(
            prompt=normalized["prompt"],
            constants=normalized["constants"],
            state=(normalized["numeric_prefix"],),
            pieces=pieces,
            raw_scores=scores,
            position=normalized["position"],
            row_id=normalized["case_id"],
            decode_mode=normalized["mode"],
        )
        if step["outcome"] == "constrained" and step["chosen_token"]["id"] != transition_token_id:
            raise ValueError(f"{normalized['case_id']}: transition token is not in its allowed set")
        if step["outcome"] == "fallback_unconstrained" and step["raw_top_choice"]["id"] != transition_token_id:
            raise AssertionError("fallback argmax does not match transition token")
        vectors.append(
            {
                "case_id": normalized["case_id"],
                "position": normalized["position"],
                "prompt_numbers_S": step["prompt_numbers_S"],
                "constants_C": step["constants_C"],
                "allowed_numbers_union": step["allowed_numbers_union"],
                "allowed_token_ids": sorted(step["allowed_token_ids"]),
                "outcome": step["outcome"],
                "fallback_reason": step["fallback_reason"],
                "chosen_token_id": step["chosen_token"]["id"],
                "next_numeric_prefix": step["next_numeric_prefix"],
                "transition_valid": step["outcome"] == "constrained",
            }
        )
    content = {
        "schema": SCHEMA,
        "result_label": result_label,
        "metadata": {
            "grammar_sha256": grammar_sha256,
            "tokenizer_sha256": tokenizer_sha256,
            "source_run_sha256": source_run_sha256,
            "constraint_source_sha256": constraint_source_sha256,
            "token_order": "ascending token ID; ties select the lowest allowed token ID",
            "fallback": "if no token is allowed, choose the supplied unconstrained argmax",
        },
        "token_vocabulary": {str(token): _piece_for_token(token) for token in sorted(EXPRESSION_TOKEN_IDS)},
        "cases": normalized_cases,
        "vectors": vectors,
    }
    content["fingerprint_sha256"] = vector_fingerprint(content)
    return content


def _piece_for_token(token_id: int) -> str:
    if token_id in DIGIT_CHARACTER_BY_TOKEN_ID:
        return DIGIT_CHARACTER_BY_TOKEN_ID[token_id]
    return {
        CALC_CLOSE_TOKEN_ID: "</calc>",
        MINUS_TOKEN_ID: "-",
        STAR_TOKEN_ID: "*",
        PLUS_TOKEN_ID: "+",
        SLASH_TOKEN_ID: "/",
        PERCENT_TOKEN_ID: "%",
        OPEN_BRACKET_TOKEN_ID: "(",
        CLOSE_BRACKET_TOKEN_ID: ")",
    }[token_id]


def default_cases() -> list[dict]:
    """Small synthetic states covering signs, prefix collisions, invalid states, and fallback."""
    pieces = {token: _piece_for_token(token) for token in sorted(EXPRESSION_TOKEN_IDS)}
    return [
        {"case_id": "negative-sign", "position": 0, "prompt": "value 6", "constants": [],
         "mode": "grammar", "numeric_prefix": "", "pieces": pieces, "transition_token_id": MINUS_TOKEN_ID},
        {"case_id": "prefix-collision-905", "position": 1, "prompt": "905 or 351", "constants": [],
         "mode": "numbers", "numeric_prefix": "9", "pieces": pieces,
         "transition_token_id": DIGIT_CHARACTER_BY_TOKEN_ID_INV["0"]},
        {"case_id": "invalid-prefix-fallback", "position": None, "prompt": "value 6", "constants": [],
         "mode": "grammar", "numeric_prefix": "8", "pieces": pieces,
         "transition_token_id": PLUS_TOKEN_ID},
        {"case_id": "real-zero-position", "position": 0, "prompt": "value 0", "constants": [],
         "mode": "numbers", "numeric_prefix": "", "pieces": pieces,
         "transition_token_id": DIGIT_CHARACTER_BY_TOKEN_ID_INV["0"]},
    ]


DIGIT_CHARACTER_BY_TOKEN_ID_INV = {character: token for token, character in DIGIT_CHARACTER_BY_TOKEN_ID.items()}


def build_default_bundle(tokenizer_path: str | Path) -> dict:
    """Build synthetic vectors fingerprinted against the current grammar and tokenizer files."""
    tokenizer_digest = sha256_file(tokenizer_path)
    source_file = Path(__file__).resolve().parents[3] / "reference" / "stage3_calc_constraint.py"
    grammar_digest = sha256_bytes(canonical_json_bytes({
        "constraint_version": "constrained-calc-v1",
        "numeric_rule": "digits extend a prefix of a prompt number or explicit constant",
        "number_termination_rule": "a non-empty numeric prefix may end only if it is allowed",
        "operator_characters": "+-*/%()",
        "tokens": [[token, _piece_for_token(token)] for token in sorted(EXPRESSION_TOKEN_IDS)],
    }))
    source_digest = sha256_file(source_file)
    source_run_digest = sha256_bytes(canonical_json_bytes(default_cases()))
    return export_constraint_golden_vectors(
        default_cases(), grammar_sha256=grammar_digest, tokenizer_sha256=tokenizer_digest,
        source_run_sha256=source_run_digest, constraint_source_sha256=source_digest,
    )


def write_bundle(path: str | Path, bundle: Mapping[str, object]) -> None:
    """Validate and atomically publish a complete JSON bundle at the requested path."""
    expected = vector_fingerprint({key: value for key, value in bundle.items() if key != "fingerprint_sha256"})
    if bundle.get("schema") != SCHEMA or bundle.get("fingerprint_sha256") != expected:
        raise ValueError("bundle schema or content fingerprint is invalid")
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb", prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent, delete=False
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)
            temporary_file.write(json.dumps(bundle, indent=2, ensure_ascii=False).encode("utf-8") + b"\n")
            temporary_file.flush()
            os.fsync(temporary_file.fileno())
        decoded = json.loads(temporary_path.read_text())
        if decoded.get("fingerprint_sha256") != expected:
            raise ValueError("temporary vector bundle failed fingerprint verification")
        os.replace(temporary_path, destination)
        temporary_path = None
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Export R61 constrained decoding golden vectors")
    parser.add_argument("--tokenizer", type=Path, required=True, help="tok_v1 tokenizer model for provenance hash")
    parser.add_argument("--output", type=Path, required=True, help="output JSON path")
    arguments = parser.parse_args()
    bundle = build_default_bundle(arguments.tokenizer)
    write_bundle(arguments.output, bundle)
    print(f"[host-int] wrote {len(bundle['vectors'])} vectors fingerprint={bundle['fingerprint_sha256']}")


if __name__ == "__main__":
    main()
