"""F51 probe split generator: evaluator-verified prompts with digit lengths 1 to 6, operators and phrasing arms.

Probes are development-side rows in the Stage 3 chat format. Every answer is computed by the project's evaluator
(reference/stage3_calc_evaluator.py) and must be a finite result with no range or syntax error. Overlap with training
rows, selection rows, and the eval is checked by hash of the normalized user prompt. The eval itself is never read here.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
import unicodedata
from collections.abc import Iterable
from pathlib import Path

from reference.stage3_calc_evaluator import CalcRangeError, CalcSyntaxError, evaluate_expression

NORMALIZATION_VERSION = "probe-normalize-v1"
GENERATOR_VERSION = "probe-generator-v1"
_NON_PROMPT_CHARACTERS = re.compile(r"[^a-z0-9+\-*/%() ]")
OPERATORS = ("+", "-", "*", "/")
PHRASINGS = (
    "what is {expression}",
    "{expression} = ?",
    "compute {expression}",
)
WORD_OPERATORS = {"+": "plus", "-": "minus", "*": "times", "/": "divided by"}


def normalize_prompt(text: str) -> str:
    """Shared normalization for generator and overlap check: NFKC, lowercase, keep letters, digits and operators,
    collapse whitespace, strip. Punctuation such as '?' and '.' is dropped."""
    folded = unicodedata.normalize("NFKC", text).lower()
    folded = _NON_PROMPT_CHARACTERS.sub(" ", folded)
    return re.sub(r"\s+", " ", folded).strip()


def prompt_hash(text: str) -> str:
    return hashlib.sha256(normalize_prompt(text).encode("utf-8")).hexdigest()


def user_prompt_text(row: dict) -> str:
    """The first user turn, which is what the overlap check compares."""
    for turn in row.get("turns", []):
        if turn.get("role") == "user":
            return turn["text"]
    raise ValueError("row has no user turn")


def evaluator_verified_row(row: dict) -> bool:
    """True when the bot reply's <calc> expression evaluates without range or syntax error to the stated result."""
    reply = row["turns"][1]["text"]
    expression = reply[len("<calc>"): reply.index("</calc>")]
    stated = reply[reply.index("</calc>") + len("</calc>"):].rstrip(".")
    try:
        return str(evaluate_expression(expression)) == stated
    except (CalcSyntaxError, CalcRangeError):
        return False


def _operand(rng: random.Random, digits: int) -> int:
    low = 1 if digits == 1 else 10 ** (digits - 1)
    return rng.randint(low, 10**digits - 1)


def _candidate(rng: random.Random, digits: int) -> tuple[str, str] | None:
    """One (expression, operator class) pair whose largest literal has `digits` digits, or None to retry."""
    shape = rng.choice(("binary", "binary", "precedence"))
    operator = rng.choice(OPERATORS)
    if shape == "precedence":
        a, b, c = _operand(rng, digits), _operand(rng, rng.randint(1, digits)), _operand(rng, rng.randint(1, digits))
        expression = f"{a}+{b}*{c}" if rng.random() < 0.5 else f"{a}*{b}+{c}"
        return expression, "precedence"
    if operator == "/":
        divisor = _operand(rng, max(1, digits // 2))
        quotient = _operand(rng, max(1, digits - len(str(divisor)) + 1))
        dividend = divisor * quotient
        if len(str(dividend)) != digits or len(str(divisor)) > 7:
            return None
        return f"{dividend}/{divisor}", "division"
    left, right = _operand(rng, digits), _operand(rng, digits)
    if len(str(left)) > 7 or len(str(right)) > 7:
        return None
    return f"{left}{operator}{right}", "binary"


def _evaluated(expression: str) -> str | None:
    """The evaluator's result string, or None when the expression is out of grammar or out of range."""
    try:
        return str(evaluate_expression(expression))
    except (CalcSyntaxError, CalcRangeError):
        return None


def actual_digit_length(expression: str) -> int:
    """Digits in the longest literal of the expression (what the bucket means, not the requested target)."""
    return max(len(literal) for literal in re.findall(r"\d+", expression))


def _row_for(expression: str, *, result: str, digits: int, operator_class: str, phrasing_index: int,
             style: str) -> dict:
    user_text = PHRASINGS[phrasing_index].format(expression=expression.replace("*", " * ").replace("/", " / ")
                                                 .replace("+", " + ").replace("-", " - "))
    bot_text = f"<calc>{expression}</calc>{result}."
    row = {"style": style, "category": "probe", "turns": [{"role": "user", "text": user_text},
                                                          {"role": "bot", "text": bot_text}]}
    row["probe_meta"] = {
        "digit_length": actual_digit_length(expression),
        "operator_class": operator_class,
        "phrasing_arm": phrasing_index,
        "expression": expression,
        "normalized_hash": prompt_hash(user_text),
        "generator": GENERATOR_VERSION,
        "normalization": NORMALIZATION_VERSION,
    }
    return row


def generate_probe_rows(*, count: int, seed: int, excluded_hashes: Iterable[str]) -> list[dict]:
    """Generate `count` verified probes, balanced across digit lengths 1 to 6, without duplicates or excluded hashes."""
    if count <= 0:
        raise ValueError("count must be positive")
    excluded = set(excluded_hashes)
    rng = random.Random(seed)
    rows: list[dict] = []
    seen = set(excluded)
    per_bucket_target = -(-count // 6)  # ceiling: each digit length 1 to 6 gets an equal quota
    filled = {digits: 0 for digits in range(1, 7)}
    attempts = 0
    while len(rows) < count:
        attempts += 1
        if attempts > count * 400:
            raise RuntimeError(f"could not generate {count} distinct verified probes in {attempts} attempts")
        digits = rng.randint(1, 6)
        candidate = _candidate(rng, digits)
        if candidate is None:
            continue
        expression, operator_class = candidate
        actual = actual_digit_length(expression)
        if filled[actual] >= per_bucket_target:
            continue
        result = _evaluated(expression)
        if result is None:
            continue
        phrasing_index = rng.randrange(len(PHRASINGS))
        style = "ste" if rng.random() < 0.5 else "normal"
        row = _row_for(expression, result=result, digits=digits, operator_class=operator_class,
                       phrasing_index=phrasing_index, style=style)
        if row["probe_meta"]["normalized_hash"] in seen:
            continue
        if not evaluator_verified_row(row):
            continue
        seen.add(row["probe_meta"]["normalized_hash"])
        filled[actual] += 1
        rows.append(row)
    for index, row in enumerate(rows):
        row["probe_index"] = index
    return rows


def replace_probes(rows: list[dict], *, drop_indices: set[int], seed: int, excluded_hashes: Iterable[str]) -> list[dict]:
    """Replace the probes at drop_indices. Kept rows are unchanged. Replacements avoid kept, dropped and excluded hashes."""
    if not drop_indices:
        return list(rows)
    if any(index < 0 or index >= len(rows) for index in drop_indices):
        raise ValueError("drop index outside the probe file")
    kept_hashes = {row["probe_meta"]["normalized_hash"] for index, row in enumerate(rows) if index not in drop_indices}
    dropped_hashes = {rows[index]["probe_meta"]["normalized_hash"] for index in drop_indices}
    replacements = generate_probe_rows(count=len(drop_indices), seed=seed,
                                       excluded_hashes=kept_hashes | dropped_hashes | set(excluded_hashes))
    result = [dict(row) for row in rows]
    for index, replacement in zip(sorted(drop_indices), replacements, strict=True):
        replacement["probe_index"] = index
        result[index] = replacement
    return result


def all_user_turn_hashes(row: dict) -> list[str]:
    """Hashes of every user turn of a row: exclusion uses all of them, so no user text can slip through."""
    texts = [turn["text"] for turn in row.get("turns", []) if turn.get("role") == "user"]
    if not texts:
        raise ValueError("row has no user turn")
    return [prompt_hash(text) for text in texts]


def _user_hashes_from_jsonl(path: Path) -> set[str]:
    hashes: set[str] = set()
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if line.strip():
                try:
                    hashes.update(all_user_turn_hashes(json.loads(line)))
                except (ValueError, KeyError, TypeError) as error:
                    raise ValueError(f"{path} line {line_number} has no usable user turn") from error
    return hashes


def build_candidate(*, out_directory: Path, seed: int, count: int, training_paths: list[Path],
                    selection_prompts: list[str], selection_rows: int) -> dict:
    """Write a candidate probe file and manifest. The candidate is NOT frozen until the owner's eval overlap check is 0."""
    out_directory = Path(out_directory)
    if out_directory.exists():
        raise FileExistsError(f"refusing to overwrite {out_directory}")
    excluded: set[str] = set()
    sources = {}
    for path in training_paths:
        hashes = _user_hashes_from_jsonl(Path(path))
        excluded |= hashes
        sources[str(path)] = {"sha256": hashlib.sha256(Path(path).read_bytes()).hexdigest(), "distinct_prompts": len(hashes)}
    selection_hashes = {prompt_hash(text) for text in selection_prompts}
    excluded |= selection_hashes
    rows = generate_probe_rows(count=count, seed=seed, excluded_hashes=excluded)
    probe_hashes = [row["probe_meta"]["normalized_hash"] for row in rows]
    overlap_count = sum(1 for digest in probe_hashes if digest in excluded)
    out_directory.mkdir(parents=True)
    (out_directory / "candidate_probes.jsonl").write_text(
        "\n".join(json.dumps(row, sort_keys=True) for row in rows) + "\n", encoding="utf-8")
    manifest = {
        "stage": "F51 probe split candidate",
        "frozen": False,
        "generator": GENERATOR_VERSION,
        "normalization": NORMALIZATION_VERSION,
        "seed": seed,
        "probe_count": len(rows),
        "digit_length_counts": {str(d): sum(1 for r in rows if r["probe_meta"]["digit_length"] == d) for d in range(1, 7)},
        "operator_class_counts": {c: sum(1 for r in rows if r["probe_meta"]["operator_class"] == c)
                                  for c in ("binary", "precedence", "division")},
        "training_sources": sources,
        "selection_rows": selection_rows,
        "selection_user_turns": len(selection_prompts),
        "overlap_with_training_or_selection": overlap_count,
        "eval_overlap_status": "pending owner run of tools/probe_eval_overlap_check.py",
    }
    (out_directory / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest
