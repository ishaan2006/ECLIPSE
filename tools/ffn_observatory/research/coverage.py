"""O8 training-coverage lookup: how many TRAINING rows look like a failing prompt [host].

A prompt's coverage key has three nested levels:
  template            the user text with every digit run replaced by "#", lowercased, whitespace collapsed
  operator            the binary operators of the gold calc expression, in order (for example "/" or "*/")
  digit lengths       the digit count of each numeric literal of the gold expression, in order (for example (2, 2))

Only training files are read. The caller passes the paths; the defaults are the two Stage 3 training files. If any
training file is missing, the report says COVERAGE_UNKNOWN and every count is None. A missing file is never reported
as zero coverage.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

COVERAGE_KNOWN = "known"
COVERAGE_UNKNOWN = "coverage unknown"

DEFAULT_TRAINING_FILE_PATHS = (
    Path("datasets/stage3_chat/train/chat_train_45tok.jsonl"),
    Path("datasets/stage3_chat/arithmetic/arith_unit_train.jsonl"),
)

_CALC_BLOCK_PATTERN = re.compile(r"<calc>(.*?)</calc>", re.DOTALL)
_DIGIT_RUN_PATTERN = re.compile(r"\d+")
_BINARY_OPERATOR_CHARACTERS = "+-*/%"
NORMALIZATION_VERSION = "coverage-v2-lowercase-digit-mask-ws-collapse"


@dataclass(frozen=True)
class PromptCoverageKeys:
    template: str
    operator: str
    digit_lengths: tuple[int, ...]
    operand_order: tuple[str, ...]
    normalized_prompt: str
    normalized_expression: str
    prompt_fingerprint: str
    expression_fingerprint: str


@dataclass(frozen=True)
class TrainingCoverageReport:
    status: str
    template_rows: int | None
    template_and_operator_rows: int | None
    template_operator_digit_lengths_rows: int | None
    missing_training_files: tuple[str, ...]
    exact_rows: int | None = None
    template_operator_operand_order_rows: int | None = None
    category_rows: int | None = None
    prompt_fingerprint_rows: int | None = None
    expression_fingerprint_rows: int | None = None
    dataset_sha256: tuple[tuple[str, str], ...] = ()
    normalization_version: str = NORMALIZATION_VERSION


def _template_of_user_text(user_text: str) -> str:
    digits_replaced = _DIGIT_RUN_PATTERN.sub("#", user_text.lower())
    return " ".join(digits_replaced.split())


def _binary_operators_of_expression(expression: str) -> str:
    operators: list[str] = []
    previous_significant_character = ""
    for character in expression:
        if character.isspace():
            continue
        is_binary_position = previous_significant_character.isdigit() or previous_significant_character == ")"
        if character in _BINARY_OPERATOR_CHARACTERS and is_binary_position:
            operators.append(character)
        previous_significant_character = character
    return "".join(operators)


def build_prompt_coverage_keys(prompt_user_text: str, gold_calc_expression: str) -> PromptCoverageKeys:
    if not isinstance(prompt_user_text, str) or not prompt_user_text.strip():
        raise ValueError("prompt_user_text must be a non-empty string")
    if not isinstance(gold_calc_expression, str) or not gold_calc_expression.strip():
        raise ValueError("gold calc expression must be a non-empty string")
    normalized_prompt = " ".join(prompt_user_text.casefold().split())
    normalized_expression = "".join(gold_calc_expression.split())
    return PromptCoverageKeys(
        template=_template_of_user_text(prompt_user_text),
        operator=_binary_operators_of_expression(gold_calc_expression),
        digit_lengths=tuple(len(literal) for literal in _DIGIT_RUN_PATTERN.findall(gold_calc_expression)),
        operand_order=tuple(_DIGIT_RUN_PATTERN.findall(gold_calc_expression)),
        normalized_prompt=normalized_prompt,
        normalized_expression=normalized_expression,
        prompt_fingerprint=hashlib.sha256(normalized_prompt.encode("utf-8")).hexdigest(),
        expression_fingerprint=hashlib.sha256(normalized_expression.encode("utf-8")).hexdigest(),
    )


def _user_text_and_calc_expression_of_row(row: object, source_description: str) -> tuple[str, str | None]:
    if not isinstance(row, dict) or not isinstance(row.get("turns"), list):
        raise TypeError(f"{source_description}: row has no 'turns' list")
    user_texts = [turn.get("text") for turn in row["turns"] if isinstance(turn, dict) and turn.get("role") == "user"]
    bot_texts = [turn.get("text") for turn in row["turns"] if isinstance(turn, dict) and turn.get("role") == "bot"]
    if not user_texts or not isinstance(user_texts[0], str):
        raise ValueError(f"{source_description}: row has no user text")
    calc_expression: str | None = None
    for bot_text in bot_texts:
        if isinstance(bot_text, str):
            calc_match = _CALC_BLOCK_PATTERN.search(bot_text)
            if calc_match is not None:
                calc_expression = calc_match.group(1)
                break
    return user_texts[0], calc_expression


def training_coverage_for_prompt(
    prompt_user_text: str,
    gold_calc_expression: str,
    training_file_paths: Sequence[Path] = DEFAULT_TRAINING_FILE_PATHS,
    *,
    prompt_category: str | None = None,
) -> TrainingCoverageReport:
    prompt_keys = build_prompt_coverage_keys(prompt_user_text, gold_calc_expression)
    paths = [Path(path) for path in training_file_paths]
    missing_files = tuple(str(path) for path in paths if not path.is_file())
    if missing_files:
        return TrainingCoverageReport(
            status=COVERAGE_UNKNOWN,
            template_rows=None,
            template_and_operator_rows=None,
            template_operator_digit_lengths_rows=None,
            missing_training_files=missing_files,
            exact_rows=None,
            template_operator_operand_order_rows=None,
            category_rows=None,
            prompt_fingerprint_rows=None,
            expression_fingerprint_rows=None,
        )

    template_rows = 0
    template_and_operator_rows = 0
    template_operator_digit_lengths_rows = 0
    exact_rows = 0
    template_operator_operand_order_rows = 0
    category_rows = 0
    prompt_fingerprint_rows = 0
    expression_fingerprint_rows = 0
    dataset_hashes: list[tuple[str, str]] = []
    for path in paths:
        dataset_hash = hashlib.sha256()
        with path.open(encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                dataset_hash.update(line.encode("utf-8"))
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError as error:
                    raise ValueError(f"{path}:{line_number} is not valid JSON") from error
                user_text, calc_expression = _user_text_and_calc_expression_of_row(row, f"{path}:{line_number}")
                normalized_prompt = " ".join(user_text.casefold().split())
                row_prompt_fingerprint = hashlib.sha256(normalized_prompt.encode("utf-8")).hexdigest()
                if row_prompt_fingerprint == prompt_keys.prompt_fingerprint:
                    prompt_fingerprint_rows += 1
                if normalized_prompt == prompt_keys.normalized_prompt and calc_expression is not None:
                    normalized_expression = "".join(calc_expression.split())
                    expression_fingerprint = hashlib.sha256(normalized_expression.encode("utf-8")).hexdigest()
                    if expression_fingerprint == prompt_keys.expression_fingerprint:
                        expression_fingerprint_rows += 1
                        exact_rows += 1
                if _template_of_user_text(user_text) != prompt_keys.template:
                    continue
                template_rows += 1
                if prompt_category is not None and row.get("category") == prompt_category:
                    category_rows += 1
                if calc_expression is None:
                    continue
                if _binary_operators_of_expression(calc_expression) != prompt_keys.operator:
                    continue
                template_and_operator_rows += 1
                row_digit_lengths = tuple(len(literal) for literal in _DIGIT_RUN_PATTERN.findall(calc_expression))
                row_operand_order = tuple(_DIGIT_RUN_PATTERN.findall(calc_expression))
                if row_operand_order == prompt_keys.operand_order:
                    template_operator_operand_order_rows += 1
                if row_digit_lengths == prompt_keys.digit_lengths:
                    template_operator_digit_lengths_rows += 1
        dataset_hashes.append((str(path), dataset_hash.hexdigest()))

    return TrainingCoverageReport(
        status=COVERAGE_KNOWN,
        template_rows=template_rows,
        template_and_operator_rows=template_and_operator_rows,
        template_operator_digit_lengths_rows=template_operator_digit_lengths_rows,
        missing_training_files=(),
        exact_rows=exact_rows,
        template_operator_operand_order_rows=template_operator_operand_order_rows,
        category_rows=category_rows if prompt_category is not None else None,
        prompt_fingerprint_rows=prompt_fingerprint_rows,
        expression_fingerprint_rows=expression_fingerprint_rows,
        dataset_sha256=tuple(dataset_hashes),
    )
