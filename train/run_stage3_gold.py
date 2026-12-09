"""Generate the provisional Stage 3 gold corpus through the Codex account."""

from __future__ import annotations

import json
import random
import time
from pathlib import Path

from train.run_stage3_pilot import _write_global_filtered
from train.stage3_chat_generation import CodexUsageLimitError, run_batch


def _load_gold_records(output_directory: Path) -> list[dict]:
    records = []
    for path in sorted((output_directory / "accepted").glob("gold_*.jsonl")):
        with path.open(encoding="utf-8") as source:
            records.extend(json.loads(line) for line in source if line.strip())
    return records


def run_gold(output_directory: Path, target: int = 400) -> int:
    output_directory.mkdir(parents=True, exist_ok=True)
    choice_path = output_directory / "model_choice.json"
    choice = json.loads(choice_path.read_text()) if choice_path.exists() else {"model": "gpt-6-astra"}
    model = choice.get("model")
    started = time.monotonic()
    manifest_path = output_directory / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {"finished_batch_ids": []}
    completed = [int(name.removeprefix("gold_")) for name in manifest.get("finished_batch_ids", []) if name.startswith("gold_") and name.removeprefix("gold_").isdigit()]
    attempt = max(completed, default=-1) + 1
    accepted = _write_global_filtered(output_directory, _load_gold_records(output_directory))
    while accepted < target:
        batch_id = f"gold_{attempt:03d}"
        try:
            run_batch(batch_id=batch_id, count=5, kind="gold", output_directory=output_directory, model=model)
        except CodexUsageLimitError:
            raise
        except RuntimeError as error:
            message = str(error).casefold()
            unavailable = any(s in message for s in ("not found", "not available", "unknown model", "does not exist", "unsupported"))
            if model != "gpt-6-astra" or not unavailable:
                raise
            model = None
            choice = {"model": "Codex default", "fallback_reason": "gpt-6-astra unavailable"}
            choice_path.write_text(json.dumps(choice, indent=2) + "\n")
            continue
        if model:
            choice = {"model": model}
        choice_path.write_text(json.dumps(choice, indent=2) + "\n")
        accepted = _write_global_filtered(output_directory, _load_gold_records(output_directory))
        attempt += 1
        (output_directory / "progress.json").write_text(json.dumps({"accepted_global": accepted, "target": target, "completed_batches": attempt, "elapsed_seconds": round(time.monotonic()-started, 1)}, indent=2) + "\n")
    rows = _load_gold_records(output_directory)
    rng = random.Random(20261112)
    all_rows = [json.loads(line) for line in (output_directory / "accepted_global.jsonl").read_text().splitlines() if line]
    few_shot = rng.sample(all_rows, min(3, len(all_rows)))
    (output_directory / "few_shot.json").write_text(json.dumps(few_shot, ensure_ascii=True, indent=2) + "\n")
    manifest = json.loads((output_directory / "manifest.json").read_text())
    stats = json.loads((output_directory / "stats.json").read_text())
    (output_directory / "README.txt").write_text(
        "Stage 3 provisional gold corpus\n"
        f"Globally filtered conversations: {accepted}\n"
        f"Raw accepted-in-batch rows: {len(rows)}\n"
        f"Generation calls including rewrite calls: {manifest.get('calls', 0)}\n"
        f"Elapsed seconds: {round(time.monotonic()-started, 1)}\n"
        f"Model: {choice.get('model')}\n"
        f"Rejections: {json.dumps(stats.get('rejected', {}), sort_keys=True)}\n"
        "Status: PROVISIONAL. See HUMAN_QUEUE.md H013 for owner review.\n"
        "Review datasets/stage3_chat/gold/accepted_global.jsonl; use 1-based line numbers.\n"
    )
    return accepted


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-directory", type=Path, required=True)
    parser.add_argument("--target", type=int, default=400)
    args = parser.parse_args()
    print(run_gold(args.output_directory, args.target))
