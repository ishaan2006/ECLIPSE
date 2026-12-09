"""Seed for S3-Train-4: Fast dataset encoding + batching for train_v1.jsonl."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import sentencepiece as spm
import torch

from train.stage3_dataset import EncodedChatExample, encode_conversation_with_bot_and_calc_mask


# EVOLVE-BLOCK-START
def load_dataset_fast(
    jsonl_path: Path,
    processor: spm.SentencePieceProcessor,
    max_seq_len: int = 128,
    cache_dir: Path | None = None,
) -> object:
    """Load and encode chat JSONL into a batch-ready dataset object."""
    examples: list[EncodedChatExample] = []
    with jsonl_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            encoded = encode_conversation_with_bot_and_calc_mask(row, processor)
            if len(encoded.token_ids) > max_seq_len + 1:
                encoded = EncodedChatExample(
                    token_ids=encoded.token_ids[: max_seq_len + 1],
                    loss_mask=encoded.loss_mask[: max_seq_len + 1],
                    style=encoded.style,
                    category=encoded.category,
                    raw_conversation=encoded.raw_conversation,
                )
            if sum(encoded.loss_mask[1:]) > 0:
                examples.append(encoded)
    return examples


def sample_batch_fast(
    dataset: object,
    indices: np.ndarray,
    seq_len: int,
    device: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return `(inputs [B, T], targets [B, T], target_mask [B, T])` for fixed `indices`."""
    examples: list[EncodedChatExample] = dataset  # type: ignore[assignment]
    batch_size = len(indices)
    inputs = np.full((batch_size, seq_len), 2, dtype=np.int64)
    targets = np.full((batch_size, seq_len), 2, dtype=np.int64)
    masks = np.zeros((batch_size, seq_len), dtype=np.float32)

    for b_idx, ex_idx in enumerate(indices):
        ex = examples[int(ex_idx)]
        t_len = min(seq_len, len(ex.token_ids) - 1)
        if t_len <= 0:
            continue
        inputs[b_idx, :t_len] = ex.token_ids[:t_len]
        targets[b_idx, :t_len] = ex.token_ids[1 : t_len + 1]
        masks[b_idx, :t_len] = ex.loss_mask[1 : t_len + 1]

    return (
        torch.from_numpy(inputs).to(device),
        torch.from_numpy(targets).to(device),
        torch.from_numpy(masks).to(device),
    )


# EVOLVE-BLOCK-END
