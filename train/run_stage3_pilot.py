"""Generate and globally deduplicate the 100-conversation Stage 3 pilot."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from train.stage3_chat_filters import filter_conversations
from train.stage3_chat_generation import CodexUsageLimitError, run_batch


def _load_accepted_records(output_directory: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for path in sorted((output_directory / "accepted").glob("pilot_*.jsonl")):
        with path.open(encoding="utf-8") as source:
            records.extend(json.loads(line) for line in source if line.strip())
    return records


def _next_batch_number(output_directory: Path) -> int:
    manifest_path = output_directory / "manifest.json"
    if not manifest_path.exists():
        return 0
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    numbers = [
        int(batch_id.removeprefix("pilot_"))
        for batch_id in manifest.get("finished_batch_ids", [])
        if batch_id.startswith("pilot_") and batch_id.removeprefix("pilot_").isdigit()
    ]
    return max(numbers, default=-1) + 1


def _write_global_filtered(output_directory: Path, records: list[dict[str, Any]]) -> int:
    deduplicated, _ = filter_conversations(records)
    output_path = output_directory / "accepted_global.jsonl"
    temporary_path = output_path.with_suffix(".jsonl.tmp")
    temporary_path.write_text(
        "".join(json.dumps(record, ensure_ascii=True) + "\n" for record in deduplicated),
        encoding="utf-8",
    )
    temporary_path.replace(output_path)
    return len(deduplicated)


def _model_is_unavailable(error: RuntimeError) -> bool:
    message = str(error).casefold()
    return "model" in message and any(
        marker in message for marker in ("not found", "not available", "unknown model", "does not exist")
    )


def run_pilot(output_directory: Path, target_conversations: int = 100) -> int:
    if target_conversations != 100:
        raise ValueError("the Stage 3 pilot target is fixed at 100 conversations")
    output_directory.mkdir(parents=True, exist_ok=True)
    model: str | None = "gpt-6-luna"
    model_choice_path = output_directory / "model_choice.json"
    if model_choice_path.exists():
        saved_choice = json.loads(model_choice_path.read_text(encoding="utf-8"))
        model = saved_choice.get("model")

    next_batch_number = _next_batch_number(output_directory)
    accepted_count = _write_global_filtered(output_directory, _load_accepted_records(output_directory))
    while accepted_count < target_conversations:
        batch_id = f"pilot_{next_batch_number:03d}"
        try:
            run_batch(
                batch_id=batch_id,
                count=10,
                kind="bulk",
                output_directory=output_directory,
                model=model,
            )
        except CodexUsageLimitError:
            raise
        except RuntimeError as error:
            if model is None or not _model_is_unavailable(error):
                raise
            model = None
            model_choice_path.write_text(
                json.dumps(
                    {
                        "model": None,
                        "fallback_reason": "gpt-6-luna was unavailable; Codex default selected",
                    },
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )
            continue

        if model_choice_path.exists() and json.loads(model_choice_path.read_text(encoding="utf-8")).get("model") is None:
            pass
        else:
            model_choice_path.write_text(
                json.dumps({"model": model or "Codex default"}, indent=2) + "\n", encoding="utf-8"
            )
        accepted_count = _write_global_filtered(
            output_directory, _load_accepted_records(output_directory)
        )
        next_batch_number += 1
    return accepted_count


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-directory", type=Path, required=True)
    arguments = parser.parse_args()
    print(run_pilot(arguments.output_directory))


if __name__ == "__main__":
    main()
