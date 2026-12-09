"""Resumable, one-call-at-a-time Stage 3 chat generation through Codex CLI."""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from train.stage3_chat_filters import filter_conversations, parse_generation_output, serialize_chatml

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
SCRATCH_DIRECTORY = Path("/tmp/eclipse_chatgen")
SCHEMA_PATH = REPOSITORY_ROOT / "train/stage3_chat_schema.json"
LIMIT_MARKER_PATH = REPOSITORY_ROOT / "datasets/stage3_chat/LIMIT_HIT"
PROMPT_STYLE_RULES = (
    "Use short sentences, usually 15 words or fewer. Use one statement or instruction per sentence. "
    "Prefer active voice, simple tenses, common words with one meaning, and no idioms."
)


class CodexUsageLimitError(RuntimeError):
    """Codex reported a usage, quota or rate limit."""


def _build_generation_prompt(
    *, count: int, kind: str, examples: list[dict[str, Any]] | None = None, rewrite_records: list[dict[str, Any]] | None = None
) -> str:
    if not 1 <= count <= 20:
        raise ValueError("count must be between 1 and 20")
    if kind not in ("gold", "bulk", "eval"):
        raise ValueError("kind must be gold, bulk, or eval")
    if rewrite_records is not None:
        return (
            "Rewrite the provided JSON conversations. Keep every fact and every complete <calc> expression "
            "unchanged. Do not change the digits or ERR immediately after </calc>. Keep the style and make each "
            "bot reply at most 32 words. Return a JSON object with one `conversations` array. Set `style_after` "
            "to null when a turn does not switch style. For ste style, "
            + PROMPT_STYLE_RULES
            + " For normal style, use plain, short, friendly-neutral English. Input JSON:\n"
            + json.dumps(rewrite_records, ensure_ascii=True)
        )

    few_shot = ""
    if examples:
        few_shot = "Gold style examples (copy only their style and structure):\n" + json.dumps(
            examples, ensure_ascii=True
        )
    return f"""Create {count} {kind} conversation records. Return only a JSON object with one `conversations` array.
Each object must have `style` set to `ste` or `normal`, a short `category`, and `turns`.
Each turn has `role` (`user` or `bot`) and `text`. A style-switch user turn sets `style_after` to the new style. Set `style_after` to null on every other turn.
Use one to four short user turns typed on a calculator keypad. Use about 85% ste and 15% normal styles.
No assistant persona, name, feelings, opinions, or small talk beyond a plain greeting. Never claim to be a product.
For ste style, {PROMPT_STYLE_RULES} For normal style, use plain, short, friendly-neutral English.
Use stable, well-known facts. For current events, personal data, internet facts, or facts outside offline knowledge, say you do not know and have no internet.
For arithmetic, place the exact expression in <calc>EXPR</calc>, then put its correct result immediately after </calc>. Use integer literals of at most seven digits, + - * / %, parentheses and unary minus. Division and remainder truncate toward zero. Return ERR for division by zero or a signed 24-bit overflow.
Use this approximate category mix: 20% everyday how-to and definitions, 15% simple science and nature, 15% arithmetic and unit problems, 10% calculator and math-class help, 10% brief story or sentence requests, 10% unknown-answer cases, 10% multi-turn name or number recall, 5% style changes, and 5% greetings and capabilities. Keep each bot reply at most 32 words.
{few_shot}"""


def _extract_calc_expressions(records: list[dict[str, Any]]) -> list[list[str]]:
    pattern = re.compile(r"<calc>(.*?)</calc>", re.DOTALL)
    return [
        [expression for turn in record["turns"] if turn["role"] == "bot" for expression in pattern.findall(turn["text"])]
        for record in records
    ]


def dry_run_message(raw_message: str) -> tuple[list[dict[str, Any]], dict[str, int], list[str]]:
    """Exercise parse, filter and ChatML output without writing training data."""
    parsed_records = parse_generation_output(raw_message)
    filtered_records, rejection_counts = filter_conversations(parsed_records)
    serialized_records = [serialize_chatml(record) for record in filtered_records]
    return filtered_records, rejection_counts, serialized_records


def _redact_cli_output(message: str) -> str:
    """Keep useful CLI errors while removing common credential formats."""
    message = re.sub(r"(?i)(api[_ -]?key|access[_ -]?token|authorization)\s*[:=]\s*\S+", r"\1=[REDACTED]", message)
    message = re.sub(r"\bsk-[A-Za-z0-9_-]{12,}\b", "[REDACTED]", message)
    message = re.sub(r"\beyJ[A-Za-z0-9_-]{20,}\b", "[REDACTED]", message)
    return message


def _call_with_limit_backoff(prompt: str, *, model: str | None) -> str:
    """Back off for 30, 60, then 120 minutes after repeated provider limit errors."""
    retry_count = 0
    while True:
        try:
            return call_codex_generation(prompt, model=model)
        except CodexUsageLimitError:
            backoff_seconds = min(30 * (2**retry_count), 120) * 60
            time.sleep(backoff_seconds)
            retry_count += 1


def _codex_command(prompt: str, *, output_path: Path, model: str | None = None) -> list[str]:
    command = [
        "codex",
        "exec",
        "--skip-git-repo-check",
        "--sandbox",
        "read-only",
        "--ephemeral",
        "--output-schema",
        str(SCHEMA_PATH),
        "-o",
        str(output_path),
    ]
    if model:
        command.extend(("-m", model))
    command.append(prompt)
    return command


def call_codex_generation(
    prompt: str, *, model: str | None = None, timeout_seconds: int = 600
) -> str:
    """Call Codex outside the repository, capture only its final message."""
    if timeout_seconds != 600:
        raise ValueError("Codex generation calls must use the 10-minute timeout")
    SCRATCH_DIRECTORY.mkdir(parents=True, exist_ok=True)
    output_path = SCRATCH_DIRECTORY / f"final-{os.getpid()}-{time.time_ns()}.json"
    command = _codex_command(prompt, output_path=output_path, model=model)
    try:
        result = subprocess.run(
            command,
            cwd=SCRATCH_DIRECTORY,
            text=True,
            capture_output=True,
            timeout=timeout_seconds,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError("Codex generation call exceeded 600 seconds") from exc
    if result.returncode != 0:
        combined = f"{result.stderr}\n{result.stdout}"
        if any(marker in combined.lower() for marker in ("usage limit", "rate limit", "429", "quota")):
            LIMIT_MARKER_PATH.parent.mkdir(parents=True, exist_ok=True)
            LIMIT_MARKER_PATH.write_text(
                f"{datetime.now(UTC).isoformat()}\n{_redact_cli_output(combined).strip()}\n", encoding="utf-8"
            )
            raise CodexUsageLimitError("Codex usage/rate limit reported; see datasets/stage3_chat/LIMIT_HIT")
        raise RuntimeError(f"Codex generation failed ({result.returncode}): {_redact_cli_output(combined).strip()}")
    if not output_path.is_file():
        raise RuntimeError("Codex did not write its final message to the requested output file")
    final_message = output_path.read_text(encoding="utf-8")
    output_path.unlink(missing_ok=True)
    return final_message


def _load_manifest(manifest_path: Path) -> dict[str, Any]:
    if not manifest_path.exists():
        return {"finished_batch_ids": [], "calls": 0, "conversations": 0}
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict) or not isinstance(manifest.get("finished_batch_ids"), list):
        raise TypeError("generation manifest is malformed")
    return manifest


def _write_json_atomic(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=True, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def run_batch(
    *, batch_id: str, count: int, kind: str, output_directory: Path, model: str | None = None, examples_path: Path | None = None
) -> int:
    """Run one batch exactly once; completed ids are safe to resume after interruption."""
    if not batch_id or any(character not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for character in batch_id):
        raise ValueError("batch_id may contain only letters, digits, underscore and hyphen")
    output_directory.mkdir(parents=True, exist_ok=True)
    manifest_path = output_directory / "manifest.json"
    manifest = _load_manifest(manifest_path)
    if batch_id in manifest["finished_batch_ids"]:
        return 0
    examples: list[dict[str, Any]] = []
    if examples_path:
        examples = json.loads(examples_path.read_text(encoding="utf-8"))
        if not isinstance(examples, list):
            raise ValueError("examples file must contain a JSON array")
    started_at = datetime.now(UTC)
    started_monotonic = time.monotonic()
    prompt = _build_generation_prompt(count=count, kind=kind, examples=examples or None)
    raw_message = _call_with_limit_backoff(prompt, model=model)
    raw_records = parse_generation_output(raw_message)
    if len(raw_records) != count:
        raise ValueError(f"Codex returned {len(raw_records)} rows; expected {count}")
    rewritten: list[dict[str, Any]] = []
    rewrite_calls = 0
    for start in range(0, len(raw_records), 20):
        rewrite_batch = raw_records[start : start + 20]
        rewrite_prompt = _build_generation_prompt(
            count=len(rewrite_batch), kind=kind, rewrite_records=rewrite_batch
        )
        rewritten_batch = parse_generation_output(_call_with_limit_backoff(rewrite_prompt, model=model))
        rewrite_calls += 1
        if len(rewritten_batch) != len(rewrite_batch):
            raise ValueError("style rewrite changed the number of conversations")
        if _extract_calc_expressions(rewritten_batch) != _extract_calc_expressions(rewrite_batch):
            raise ValueError("style rewrite changed a <calc> expression")
        rewritten.extend(rewritten_batch)
    filtered, rejection_counts = filter_conversations(rewritten)
    raw_path = output_directory / "raw" / f"{batch_id}.jsonl"
    accepted_path = output_directory / "accepted" / f"{batch_id}.jsonl"
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    accepted_path.parent.mkdir(parents=True, exist_ok=True)
    raw_path.write_text("".join(json.dumps(record, ensure_ascii=True) + "\n" for record in raw_records), encoding="utf-8")
    accepted_path.write_text("".join(json.dumps(record, ensure_ascii=True) + "\n" for record in filtered), encoding="utf-8")
    manifest["finished_batch_ids"].append(batch_id)
    manifest["calls"] = int(manifest.get("calls", 0)) + 1 + rewrite_calls
    manifest["conversations"] = int(manifest.get("conversations", 0)) + len(filtered)
    manifest["last_rejection_counts"] = rejection_counts
    _write_json_atomic(manifest_path, manifest)
    stats_path = output_directory / "stats.json"
    stats = json.loads(stats_path.read_text(encoding="utf-8")) if stats_path.exists() else {"accepted": 0, "rejected": {}}
    stats["accepted"] += len(filtered)
    for reason, amount in rejection_counts.items():
        stats["rejected"][reason] = stats["rejected"].get(reason, 0) + amount
    _write_json_atomic(stats_path, stats)
    usage_path = output_directory / "usage.csv"
    is_new_usage_file = not usage_path.exists()
    with usage_path.open("a", newline="", encoding="utf-8") as usage_file:
        writer = csv.writer(usage_file)
        if is_new_usage_file:
            writer.writerow(
                ("timestamp_utc", "batch_id", "kind", "calls", "filtered_conversations", "wall_time_seconds")
            )
        writer.writerow(
            (
                started_at.isoformat(),
                batch_id,
                kind,
                1 + rewrite_calls,
                len(filtered),
                f"{time.monotonic() - started_monotonic:.3f}",
            )
        )
    return len(filtered)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-id", required=True)
    parser.add_argument("--count", type=int, required=True)
    parser.add_argument("--kind", choices=("gold", "bulk", "eval"), required=True)
    parser.add_argument("--output-directory", type=Path, required=True)
    parser.add_argument("--model")
    parser.add_argument("--examples", type=Path)
    arguments = parser.parse_args()
    print(
        run_batch(
            batch_id=arguments.batch_id,
            count=arguments.count,
            kind=arguments.kind,
            output_directory=arguments.output_directory,
            model=arguments.model,
            examples_path=arguments.examples,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
