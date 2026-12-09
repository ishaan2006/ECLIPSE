"""Unit tests for train/freeze_stage3_chat_corpus.py."""

from __future__ import annotations

import json
from pathlib import Path

from train.freeze_stage3_chat_corpus import freeze_and_partition_chat_corpus


def _write_shard(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")


def test_freeze_and_partition_chat_corpus_creates_disjoint_train_and_eval_splits(tmp_path: Path) -> None:
    chat_root = tmp_path / "stage3_chat"
    (chat_root / "LIMIT_HIT").parent.mkdir(parents=True, exist_ok=True)
    (chat_root / "LIMIT_HIT").write_text("2026-11-12T12:59:23Z\nlimit\n", encoding="utf-8")

    names = [
        "Alice", "Bob", "Carol", "David", "Elena", "Frank", "Grace", "Henry",
        "Irene", "Jack", "Karen", "Liam", "Mona", "Noah", "Olivia",
    ]
    topics = [
        "alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf", "hotel",
        "india", "juliet", "kilo", "lima", "mike", "november", "oscar",
    ]
    gold_records = [
        {
            "style": "ste",
            "category": "recall",
            "turns": [
                {"role": "user", "text": f"my name is {names[i]} and code {topics[i]}"},
                {"role": "bot", "text": f"Saved {names[i]} with {topics[i]}."},
                {"role": "user", "text": f"tell me my name for {topics[i]}"},
                {"role": "bot", "text": f"Your name is {names[i]}."},
            ],
        }
        for i in range(15)
    ]
    pilot_records = [
        {
            "style": "ste",
            "category": "arithmetic",
            "turns": [
                {"role": "user", "text": f"compute {topics[i]} {10 * i + 3}*{i + 2}"},
                {"role": "bot", "text": f"<calc>{10 * i + 3}*{i + 2}</calc>{(10 * i + 3) * (i + 2)} for {topics[i]}."},
            ],
        }
        for i in range(15)
    ] + [
        {
            "style": "normal",
            "category": "everyday",
            "turns": [
                {"role": "user", "text": f"{names[i % 15]} {topics[(i * 2) % 15]} {i * 97} {chr(65 + (i % 26)) * (i % 5 + 1)}"},
                {"role": "bot", "text": f"Reply {i * 131} {topics[(i * 5) % 15]} {names[(i * 7) % 15]}."},
            ],
        }
        for i in range(35)
    ]

    _write_shard(chat_root / "gold/accepted/gold_000.jsonl", gold_records)
    _write_shard(chat_root / "pilot/accepted/pilot_000.jsonl", pilot_records)

    summary = freeze_and_partition_chat_corpus(chat_root)
    assert summary["status"] == "frozen_on_codex_usage_limit"
    assert summary["eval_recall_conversations"] == 12
    assert summary["eval_calc_conversations"] == 12
    assert summary["eval_general_conversations"] == 28
    assert summary["eval_total_conversations"] == 52
    assert summary["train_conversations"] + summary["eval_total_conversations"] == summary["combined_globally_deduplicated"]

    train_lines = set((chat_root / "train/chat_train.jsonl").read_text(encoding="utf-8").splitlines())
    eval_lines = set((chat_root / "eval/all_eval.jsonl").read_text(encoding="utf-8").splitlines())
    assert train_lines.isdisjoint(eval_lines)
    assert (chat_root / "gold/README.txt").is_file()
    assert (chat_root / "gold/few_shot.json").is_file()
