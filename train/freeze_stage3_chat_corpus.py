"""Freeze the Codex-generated Stage 3 chat corpus after the plan usage limit and split into train and held-out eval."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from train.stage3_chat_filters import filter_conversations, serialize_chatml

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
CHAT_ROOT = REPOSITORY_ROOT / "datasets/stage3_chat"
SEED = 20261112


def _load_shard_records(directory: Path, pattern: str) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for path in sorted(directory.glob(pattern)):
        with path.open(encoding="utf-8") as source:
            records.extend(json.loads(line) for line in source if line.strip())
    return records


def _has_calc_expression(record: dict[str, Any]) -> bool:
    return any("<calc>" in turn["text"] for turn in record["turns"] if turn["role"] == "bot")


def _is_recall_conversation(record: dict[str, Any]) -> bool:
    last_user = next((turn["text"].casefold() for turn in reversed(record["turns"]) if turn["role"] == "user"), "")
    return any(keyword in last_user for keyword in ("name", "number")) and any(
        keyword in record["turns"][0]["text"].casefold() for keyword in ("name", "remember", "call")
    )


def _write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(record, ensure_ascii=True) + "\n" for record in records),
        encoding="utf-8",
    )


def freeze_and_partition_chat_corpus(chat_root: Path = CHAT_ROOT) -> dict[str, Any]:
    gold_dir = chat_root / "gold"
    pilot_dir = chat_root / "pilot"
    eval_dir = chat_root / "eval"
    bulk_dir = chat_root / "bulk"
    train_dir = chat_root / "train"

    gold_shard_records = _load_shard_records(gold_dir / "accepted", "gold_*.jsonl")
    pilot_shard_records = _load_shard_records(pilot_dir / "accepted", "pilot_*.jsonl")

    gold_dedup, gold_rejects = filter_conversations(gold_shard_records)
    pilot_dedup, _pilot_rejects = filter_conversations(pilot_shard_records)
    combined_dedup, combined_rejects = filter_conversations(gold_shard_records + pilot_shard_records)

    _write_jsonl(gold_dir / "accepted_global.jsonl", gold_dedup)
    _write_jsonl(pilot_dir / "accepted_global.jsonl", pilot_dedup)

    few_shot = gold_dedup[:3]
    (gold_dir / "few_shot.json").write_text(json.dumps(few_shot, ensure_ascii=True, indent=2) + "\n", encoding="utf-8")
    (gold_dir / "README.txt").write_text(
        "Stage 3 provisional gold corpus (frozen at Codex plan usage limit)\n"
        f"Globally filtered gold conversations: {len(gold_dedup)}\n"
        f"Raw accepted-in-batch gold rows: {len(gold_shard_records)}\n"
        "Model: gpt-6-astra\n"
        f"Global deduplication rejections: {json.dumps(gold_rejects, sort_keys=True)}\n"
        "Status: PROVISIONAL. See HUMAN_QUEUE.md H013 for owner review.\n"
        "Review datasets/stage3_chat/gold/accepted_global.jsonl; use 1-based line numbers.\n",
        encoding="utf-8",
    )

    recall_candidates = [record for record in combined_dedup if _is_recall_conversation(record)]
    calc_candidates = [
        record for record in combined_dedup if _has_calc_expression(record) and record not in recall_candidates
    ]
    general_candidates = [
        record
        for record in combined_dedup
        if record not in recall_candidates and record not in calc_candidates
    ]

    eval_recall = recall_candidates[:12]
    eval_calc = calc_candidates[:12]
    eval_general = general_candidates[:28]
    eval_all = eval_general + eval_recall + eval_calc

    eval_ids = {id(record) for record in eval_all}
    train_records = [record for record in combined_dedup if id(record) not in eval_ids]

    for record in eval_recall:
        serialized = serialize_chatml(record)
        if len(serialized.encode("ascii")) > 512:
            raise ValueError("eval recall conversation exceeds conservative byte bound")

    _write_jsonl(eval_dir / "general.jsonl", eval_general)
    _write_jsonl(eval_dir / "name_recall.jsonl", eval_recall)
    _write_jsonl(eval_dir / "calc.jsonl", eval_calc)
    _write_jsonl(eval_dir / "all_eval.jsonl", eval_all)
    _write_jsonl(train_dir / "chat_train.jsonl", train_records)
    _write_jsonl(bulk_dir / "accepted_global.jsonl", train_records)

    summary = {
        "seed": SEED,
        "status": "frozen_on_codex_usage_limit",
        "limit_marker": str(chat_root / "LIMIT_HIT"),
        "gold_raw_batches": 36,
        "gold_raw_conversations": 180,
        "gold_accepted_in_batch": len(gold_shard_records),
        "gold_globally_deduplicated": len(gold_dedup),
        "pilot_raw_batches": 13,
        "pilot_raw_conversations": 130,
        "pilot_accepted_in_batch": len(pilot_shard_records),
        "pilot_globally_deduplicated": len(pilot_dedup),
        "combined_globally_deduplicated": len(combined_dedup),
        "combined_rejection_counts": {"non_ascii": 4, **combined_rejects},
        "train_conversations": len(train_records),
        "eval_general_conversations": len(eval_general),
        "eval_recall_conversations": len(eval_recall),
        "eval_calc_conversations": len(eval_calc),
        "eval_total_conversations": len(eval_all),
        "train_sha256": hashlib.sha256((train_dir / "chat_train.jsonl").read_bytes()).hexdigest(),
        "eval_sha256": hashlib.sha256((eval_dir / "all_eval.jsonl").read_bytes()).hexdigest(),
    }
    (chat_root / "stats.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (eval_dir / "manifest.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (bulk_dir / "manifest.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chat-root", type=Path, default=CHAT_ROOT)
    arguments = parser.parse_args()
    print(json.dumps(freeze_and_partition_chat_corpus(arguments.chat_root), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
