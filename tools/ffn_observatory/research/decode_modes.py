"""R27 decode-mode axis: three explicit runner modes with a per-token origin ledger. [host-int]

Modes (names fixed here, see docs/ffn_observatory/specs/R27_decode_modes.md):
  - ``no_injection``       after ``</calc>`` the runtime inserts nothing; the model simply continues.
  - ``shipped_injection``  the shipped runtime (reference/stage3_chat_runtime.py, SHIPPED_KEEP_RESULT_LEADING_SPACE)
                           inserts the standalone result encoding, including leading token 929.
  - ``strip929``           counterfactual: the same insertion with a leading token 929 removed.

Every generated token carries an origin: ``model_generated`` (argmax or constrained choice that is not a prompt
token ID), ``prompt_copied`` (model choice whose token ID also occurs in the prompt; a lexical proxy, not evidence of a
copy mechanism), or ``runtime_injected`` (inserted by the runtime after ``</calc>``). Runtime-injected tokens are never
model predictions and never count as copying, even when their IDs occur in the prompt.

Metrics are reported per mode. Pooling across modes requires an explicit flag, and records from different decode
contracts (checkpoint, tokenizer, constraint, caps, runtime source) are refused as a mode mismatch.

The decode loop mirrors ``generate_chat_reply`` step for step so it can produce the same token stream; the test suite
checks that parity for the two injecting modes. ``DUPLICATE_OF: reference/stage3_chat_runtime.py:generate_chat_reply``
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from reference.stage3_calc_constraint import CalcExpressionConstraint, collect_context_numbers
from reference.stage3_calc_evaluator import evaluate_expression_or_error
from reference.stage3_chat_runtime import (
    CALC_CLOSE_ID,
    CALC_OPEN_ID,
    CONTEXT_TOKEN_CAP,
    END_TOKEN_ID,
    REPLY_TOKEN_CAP,
    SHIPPED_CALC_CONSTRAINT_MODE,
)
from train.stage3_dataset import encode_calc_result_tokens

MODE_NO_INJECTION = "no_injection"
MODE_SHIPPED_INJECTION = "shipped_injection"
MODE_STRIP929 = "strip929"
DECODE_MODES = (MODE_NO_INJECTION, MODE_SHIPPED_INJECTION, MODE_STRIP929)

ORIGIN_MODEL_GENERATED = "model_generated"
ORIGIN_PROMPT_COPIED = "prompt_copied"
ORIGIN_RUNTIME_INJECTED = "runtime_injected"
MODEL_ORIGINS = (ORIGIN_MODEL_GENERATED, ORIGIN_PROMPT_COPIED)
ALL_ORIGINS = (*MODEL_ORIGINS, ORIGIN_RUNTIME_INJECTED)

ALLOWED_MEASUREMENT_LABELS = ("[host]", "[host-int]", "[CEmu-standin-rom]", "[ESTIMATE]")
RECORD_SCHEMA = "ffn-decode-mode-record-v1"
DECODE_MODES_VERSION = "r27-decode-modes-v1"


class IntegerLogitModel(Protocol):
    def forward(self, token_ids: Sequence[int]) -> np.ndarray: ...


class Tokenizer(Protocol):
    def encode(self, text: str, out_type: type = int) -> Sequence[int]: ...
    def decode(self, token_ids: Sequence[int]) -> str: ...


@dataclass(frozen=True)
class DecodeContract:
    """Everything that must match for two records to be comparable. The decode mode is NOT part of the contract."""

    model_sha256: str
    tokenizer_sha256: str
    measurement_label: str = "[host-int]"
    calc_constraint_mode: str | None = SHIPPED_CALC_CONSTRAINT_MODE
    max_new_tokens: int = REPLY_TOKEN_CAP
    max_context_tokens: int = CONTEXT_TOKEN_CAP

    def __post_init__(self) -> None:
        for field_name in ("model_sha256", "tokenizer_sha256"):
            value = getattr(self, field_name)
            if not isinstance(value, str) or not value:
                raise ValueError(f"{field_name} must be a non-empty string, got {value!r}")
        if self.measurement_label not in ALLOWED_MEASUREMENT_LABELS:
            raise ValueError(f"measurement_label {self.measurement_label!r} is not one of {ALLOWED_MEASUREMENT_LABELS}")
        if not 0 <= self.max_new_tokens <= REPLY_TOKEN_CAP:
            raise ValueError(f"max_new_tokens must be between 0 and {REPLY_TOKEN_CAP}, got {self.max_new_tokens}")
        if not 1 <= self.max_context_tokens <= CONTEXT_TOKEN_CAP:
            raise ValueError(f"max_context_tokens must be between 1 and {CONTEXT_TOKEN_CAP}")

    def sha256(self) -> str:
        """Content hash over the contract fields, the mode definitions and the exact runtime source bytes."""
        payload = {
            "contract": asdict(self),
            "modes_version": DECODE_MODES_VERSION,
            "mode_definitions": MODE_DEFINITIONS,
            "runtime_source_sha256": _runtime_source_sha256(),
        }
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()


MODE_DEFINITIONS: dict[str, dict[str, Any]] = {
    MODE_NO_INJECTION: {"injects_result_tokens": False, "drops_leading_token_929": None},
    MODE_SHIPPED_INJECTION: {"injects_result_tokens": True, "drops_leading_token_929": False},
    MODE_STRIP929: {"injects_result_tokens": True, "drops_leading_token_929": True},
}


@lru_cache(maxsize=1)
def _runtime_source_sha256() -> str:
    runtime_path = Path(__file__).resolve().parents[3] / "reference" / "stage3_chat_runtime.py"
    return hashlib.sha256(runtime_path.read_bytes()).hexdigest()


def _validate_mode(decode_mode: str) -> None:
    if decode_mode not in DECODE_MODES:
        raise ValueError(f"unknown decode mode {decode_mode!r}; expected one of {DECODE_MODES}")


def _injected_result_token_ids(decode_mode: str, result_text: str, tokenizer: Tokenizer) -> list[int]:
    if MODE_DEFINITIONS[decode_mode]["drops_leading_token_929"]:
        return encode_calc_result_tokens(result_text, tokenizer)  # strips a standalone leading 929
    return [int(value) for value in tokenizer.encode(result_text, out_type=int)]


def _validate_row(row: Mapping[str, Any]) -> tuple[str, list[int], str | None]:
    row_id = row.get("row_id")
    if not isinstance(row_id, str) or not row_id:
        raise ValueError(f"row_id must be a non-empty string, got {row_id!r}")
    prompt = row.get("prompt_token_ids")
    if not isinstance(prompt, Sequence) or isinstance(prompt, str) or len(prompt) == 0:
        raise ValueError(f"row {row_id!r}: prompt_token_ids must be a non-empty list")
    prompt_ids = [int(value) for value in prompt]
    gold = row.get("gold_result")
    if gold is not None and not isinstance(gold, str):
        raise ValueError(f"row {row_id!r}: gold_result must be a string or null, got {gold!r}")
    return row_id, prompt_ids, gold


def decode_row_under_mode(
    *,
    model: IntegerLogitModel,
    tokenizer: Tokenizer,
    row_id: str,
    prompt_token_ids: Sequence[int],
    gold_result: str | None,
    decode_mode: str,
    contract: DecodeContract,
) -> dict[str, Any]:
    """Decode one row under one mode and return a record with a per-token origin ledger."""
    _validate_mode(decode_mode)
    prompt = [int(value) for value in prompt_token_ids]
    prompt_set = set(prompt)
    generated: list[int] = []
    origins: list[str] = []
    injections: list[dict[str, Any]] = []
    model_call_count = 0
    in_calc = False
    calc_tokens: list[int] = []
    constraint: CalcExpressionConstraint | None = None
    first_expression: str | None = None
    first_expression_result: str | None = None
    ended = False

    while len(generated) < contract.max_new_tokens:
        context = (prompt + generated)[-contract.max_context_tokens :]
        logits = np.asarray(model.forward(context))
        model_call_count += 1
        if logits.ndim != 1 or logits.size == 0 or not np.issubdtype(logits.dtype, np.integer):
            raise TypeError("integer model must return a non-empty integer logit vector")
        token_id = int(np.argmax(logits))
        if in_calc and constraint is not None:
            candidates = constraint.allowed_token_ids()
            if candidates:
                token_id = max(candidates, key=lambda candidate: int(logits[candidate]))
                constraint.advance(token_id)
            else:
                constraint = None
        generated.append(token_id)
        origins.append(ORIGIN_PROMPT_COPIED if token_id in prompt_set else ORIGIN_MODEL_GENERATED)

        if token_id == END_TOKEN_ID:
            ended = True
            break
        if token_id == CALC_OPEN_ID:
            in_calc = True
            calc_tokens = []
            if contract.calc_constraint_mode is not None:
                constraint = CalcExpressionConstraint(
                    collect_context_numbers(prompt + generated), contract.calc_constraint_mode
                )
        elif token_id == CALC_CLOSE_ID and in_calc:
            in_calc = False
            constraint = None
            expression = tokenizer.decode(calc_tokens)
            result_text = evaluate_expression_or_error(expression)
            if first_expression is None:
                first_expression, first_expression_result = expression, result_text
            if MODE_DEFINITIONS[decode_mode]["injects_result_tokens"]:
                result_ids = _injected_result_token_ids(decode_mode, result_text, tokenizer)
                available = contract.max_new_tokens - len(generated)
                emitted = result_ids[:available]
                injections.append(
                    {
                        "generated_start_index": len(generated),
                        "expression": expression,
                        "result_text": result_text,
                        "token_ids": emitted,
                        "truncated_to_reply_cap": len(emitted) < len(result_ids),
                    }
                )
                generated.extend(emitted)
                origins.extend([ORIGIN_RUNTIME_INJECTED] * len(emitted))
        elif in_calc:
            calc_tokens.append(token_id)

    if gold_result is None:
        expression_correct: bool | None = None
    else:
        expression_correct = first_expression_result == gold_result
    return {
        "schema": RECORD_SCHEMA,
        "row_id": row_id,
        "decode_mode": decode_mode,
        "contract_sha256": contract.sha256(),
        "measurement_label": contract.measurement_label,
        "prompt_token_count": len(prompt),
        "generated_token_ids": generated,
        "origins": origins,
        "injections": injections,
        "model_call_count": model_call_count,
        "ended": ended,
        "first_expression": first_expression,
        "first_expression_result": first_expression_result,
        "gold_result": gold_result,
        "expression_correct": expression_correct,
    }


def decode_rows_under_modes(
    rows: Sequence[Mapping[str, Any]],
    *,
    model: IntegerLogitModel,
    tokenizer: Tokenizer,
    modes: Sequence[str],
    contract: DecodeContract,
) -> list[dict[str, Any]]:
    """Decode the same rows under each requested mode. Returns records ordered by mode, then row."""
    if not modes:
        raise ValueError("at least one decode mode is required")
    if len(set(modes)) != len(modes):
        raise ValueError(f"duplicate decode modes in {list(modes)}")
    for mode in modes:
        _validate_mode(mode)
    validated = [_validate_row(row) for row in rows]
    row_ids = [row_id for row_id, _, _ in validated]
    if len(set(row_ids)) != len(row_ids):
        raise ValueError("duplicate row_id in input rows")
    records: list[dict[str, Any]] = []
    for mode in modes:
        for row_id, prompt_ids, gold in validated:
            records.append(
                decode_row_under_mode(
                    model=model,
                    tokenizer=tokenizer,
                    row_id=row_id,
                    prompt_token_ids=prompt_ids,
                    gold_result=gold,
                    decode_mode=mode,
                    contract=contract,
                )
            )
    return records


def origin_ledger(record: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Per-generated-token ledger rows: index, token ID, origin. Validates the record first."""
    validate_record(record)
    return [
        {"generated_index": index, "token_id": token_id, "origin": origin}
        for index, (token_id, origin) in enumerate(zip(record["generated_token_ids"], record["origins"], strict=True))
    ]


def validate_record(record: Mapping[str, Any]) -> None:
    """Fail fast on self-inconsistent records (lengths, origins, injection spans)."""
    if record.get("schema") != RECORD_SCHEMA:
        raise ValueError(f"record schema {record.get('schema')!r} is not {RECORD_SCHEMA!r}")
    _validate_mode(record.get("decode_mode"))
    generated = record["generated_token_ids"]
    origins = record["origins"]
    if len(generated) != len(origins):
        raise ValueError(f"row {record['row_id']!r}: {len(generated)} tokens but {len(origins)} origins")
    for origin in origins:
        if origin not in ALL_ORIGINS:
            raise ValueError(f"row {record['row_id']!r}: unknown origin {origin!r}")
    injected_indices: set[int] = set()
    for injection in record["injections"]:
        start = injection["generated_start_index"]
        token_ids = injection["token_ids"]
        span = range(start, start + len(token_ids))
        if start < 0 or span.stop > len(generated):
            raise ValueError(f"row {record['row_id']!r}: injection span {list(span)} lies outside the record")
        if list(generated[start : start + len(token_ids)]) != list(token_ids):
            raise ValueError(f"row {record['row_id']!r}: injected token IDs do not match the generated tokens")
        if any(origins[index] != ORIGIN_RUNTIME_INJECTED for index in span):
            raise ValueError(f"row {record['row_id']!r}: injected tokens must carry origin runtime_injected")
        injected_indices.update(span)
    runtime_indices = {index for index, origin in enumerate(origins) if origin == ORIGIN_RUNTIME_INJECTED}
    if runtime_indices != injected_indices:
        raise ValueError(f"row {record['row_id']!r}: runtime_injected origins are not covered by injections")


def _records_by_row_and_mode(records: Sequence[Mapping[str, Any]]) -> dict[tuple[str, str], dict[str, Any]]:
    """Index records by (row, mode). An identical duplicate is tolerated; a conflicting one is an error."""
    indexed: dict[tuple[str, str], dict[str, Any]] = {}
    for record in records:
        validate_record(record)
        key = (record["row_id"], record["decode_mode"])
        if key in indexed:
            if indexed[key]["contract_sha256"] != record["contract_sha256"]:
                raise ValueError(f"mode mismatch between rows: row {key[0]!r} mode {key[1]!r} has two decode contracts")
            if indexed[key] != record:
                raise ValueError(f"conflicting duplicate records for row {key[0]!r} under mode {key[1]!r}")
            continue
        indexed[key] = dict(record)
    return indexed


def _single_contract(records: Sequence[Mapping[str, Any]]) -> str | None:
    contract_hashes = {record["contract_sha256"] for record in records}
    if len(contract_hashes) > 1:
        raise ValueError(
            f"mode mismatch between rows: {len(contract_hashes)} different decode contracts in one summary"
        )
    return next(iter(contract_hashes), None)


def _mode_summary(
    records: Sequence[Mapping[str, Any]], decode_mode: str, expected_row_ids: Sequence[str]
) -> dict[str, Any]:
    """Counts and rates for one mode. Missing rows are unknown, never zero; rates with no scored rows are null."""
    contract_hash = _single_contract(records)
    recorded_row_ids = {record["row_id"] for record in records}
    scored = [record for record in records if record["expression_correct"] is not None]
    correct = [record for record in scored if record["expression_correct"]]
    origin_counts = {origin: 0 for origin in ALL_ORIGINS}
    for record in records:
        for origin in record["origins"]:
            origin_counts[origin] += 1
    return {
        "decode_mode": decode_mode,
        "contract_sha256": contract_hash,
        "pooled_across_modes": False,
        "expected_row_count": len(expected_row_ids),
        "recorded_row_count": len(records),
        "unknown_row_count": len(expected_row_ids) - len(set(expected_row_ids) & recorded_row_ids),
        "scored_row_count": len(scored),
        "unscored_row_count": len(records) - len(scored),
        "correct_row_count": len(correct),
        "expression_correct_rate": None if not scored else len(correct) / len(scored),
        "model_generated_token_count": origin_counts[ORIGIN_MODEL_GENERATED],
        "prompt_copied_token_count": origin_counts[ORIGIN_PROMPT_COPIED],
        "runtime_injected_token_count": origin_counts[ORIGIN_RUNTIME_INJECTED],
        "model_predicted_token_count": origin_counts[ORIGIN_MODEL_GENERATED] + origin_counts[ORIGIN_PROMPT_COPIED],
        "rows_with_injection_count": sum(1 for record in records if record["injections"]),
    }


def summarize_by_mode(
    records: Sequence[Mapping[str, Any]],
    *,
    expected_row_ids: Sequence[str],
    modes: Sequence[str] = DECODE_MODES,
) -> dict[str, dict[str, Any]]:
    """Default reporting: one summary per mode. Never pools modes."""
    if len(set(expected_row_ids)) != len(expected_row_ids):
        raise ValueError("expected_row_ids contains duplicates")
    for mode in modes:
        _validate_mode(mode)
    indexed = _records_by_row_and_mode(records)
    expected_set = set(expected_row_ids)
    unexpected = sorted({row_id for row_id, _ in indexed if row_id not in expected_set})
    if unexpected:
        raise ValueError(f"records for rows outside expected_row_ids: {unexpected[:5]}")
    summaries: dict[str, dict[str, Any]] = {}
    for mode in modes:
        mode_records = [record for (_, record_mode), record in indexed.items() if record_mode == mode]
        summaries[mode] = _mode_summary(mode_records, mode, expected_row_ids)
    return summaries


def summarize_pooled_across_modes(
    records: Sequence[Mapping[str, Any]],
    *,
    expected_row_ids: Sequence[str],
    modes: Sequence[str] = DECODE_MODES,
    pooling_explicitly_requested: bool = False,
) -> dict[str, Any]:
    """Pooled counts across modes. Refused unless the caller explicitly asks for pooling."""
    if not pooling_explicitly_requested:
        raise ValueError("pooled metrics across decode modes are refused unless pooling_explicitly_requested=True")
    per_mode = summarize_by_mode(records, expected_row_ids=expected_row_ids, modes=modes)
    pooled_scored = sum(summary["scored_row_count"] for summary in per_mode.values())
    pooled_correct = sum(summary["correct_row_count"] for summary in per_mode.values())
    return {
        "pooled_across_modes": True,
        "modes": list(modes),
        "expected_row_count_per_mode": len(expected_row_ids),
        "scored_row_count": pooled_scored,
        "correct_row_count": pooled_correct,
        "expression_correct_rate": None if pooled_scored == 0 else pooled_correct / pooled_scored,
        "warning": "pooled over decode modes; row-level outcomes from different modes are not independent evidence",
    }


def join_outcomes_by_row(
    records: Sequence[Mapping[str, Any]],
    *,
    expected_row_ids: Sequence[str],
    modes: Sequence[str] = DECODE_MODES,
) -> dict[str, dict[str, bool | None]]:
    """Row -> mode -> correct (True/False), or None when the row is unknown in that mode or unscored."""
    indexed = _records_by_row_and_mode(records)
    joined: dict[str, dict[str, bool | None]] = {}
    for row_id in expected_row_ids:
        joined[row_id] = {}
        for mode in modes:
            _validate_mode(mode)
            record = indexed.get((row_id, mode))
            joined[row_id][mode] = None if record is None else record["expression_correct"]
    return joined


def load_records_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as error:
                raise ValueError(f"{path}:{line_number}: invalid JSON ({error})") from error
    return records


def _cli(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="R27: summarize decode-mode records, separated by mode by default.")
    parser.add_argument("--records", type=Path, required=True, help="JSONL file of decode-mode records")
    parser.add_argument("--expected-row-ids", type=Path, help="text file, one row_id per line (default: ids seen)")
    parser.add_argument("--pool-across-modes", action="store_true", help="explicitly request pooled metrics")
    arguments = parser.parse_args(argv)
    records = load_records_jsonl(arguments.records)
    if arguments.expected_row_ids is None:
        expected = sorted({record["row_id"] for record in records})
    else:
        lines = arguments.expected_row_ids.read_text(encoding="utf-8").splitlines()
        expected = [line.strip() for line in lines if line.strip()]
    output: dict[str, Any] = {"by_mode": summarize_by_mode(records, expected_row_ids=expected)}
    if arguments.pool_across_modes:
        output["pooled"] = summarize_pooled_across_modes(
            records, expected_row_ids=expected, pooling_explicitly_requested=True
        )
    json.dump(output, sys.stdout, indent=2, sort_keys=True)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli())
