"""Seed for S3-Train-4: Fast dataset encoding + batching for train_v1.jsonl."""
from __future__ import annotations

# EVOLVE-BLOCK-START
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import sentencepiece as spm
import torch

from train.stage3_dataset import encode_conversation_with_bot_and_calc_mask

_PAD_TOKEN_ID = 2
_IN_MEMORY_DATASET_CACHE: dict[str, _PackedDataset] = {}


class _PackedDataset:
    """Contiguous pre-padded arrays [N, max_seq_len]; staged lazily per (device, seq_len)."""

    def __init__(self, inputs: np.ndarray, targets: np.ndarray, masks: np.ndarray) -> None:
        self.inputs = inputs
        self.targets = targets
        self.masks = masks
        self._staged: dict[tuple[str, int], tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}

    def __len__(self) -> int:
        return self.inputs.shape[0]

    def staged(self, device: str, seq_len: int):
        key = (str(device), seq_len)
        hit = self._staged.get(key)
        if hit is not None:
            return hit
        n, width = self.inputs.shape
        if seq_len <= width:
            inp = np.ascontiguousarray(self.inputs[:, :seq_len])
            tgt = np.ascontiguousarray(self.targets[:, :seq_len])
            msk = np.ascontiguousarray(self.masks[:, :seq_len])
        else:
            inp = np.full((n, seq_len), _PAD_TOKEN_ID, dtype=np.int64)
            tgt = np.full((n, seq_len), _PAD_TOKEN_ID, dtype=np.int64)
            msk = np.zeros((n, seq_len), dtype=np.float32)
            inp[:, :width] = self.inputs
            tgt[:, :width] = self.targets
            msk[:, :width] = self.masks
        hit = (
            torch.from_numpy(inp).to(device),
            torch.from_numpy(tgt).to(device),
            torch.from_numpy(msk).to(device),
        )
        self._staged[key] = hit
        return hit


def _build_packed_dataset(jsonl_path, processor, max_seq_len) -> _PackedDataset:
    rows_ids: list[list[int]] = []
    rows_mask: list[list[float]] = []
    with jsonl_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            encoded = encode_conversation_with_bot_and_calc_mask(json.loads(line), processor)
            ids = encoded.token_ids[: max_seq_len + 1]
            mask = encoded.loss_mask[: max_seq_len + 1]
            if sum(mask[1:]) > 0:
                rows_ids.append(ids)
                rows_mask.append(mask)
    n = len(rows_ids)
    inputs = np.full((n, max_seq_len), _PAD_TOKEN_ID, dtype=np.int64)
    targets = np.full((n, max_seq_len), _PAD_TOKEN_ID, dtype=np.int64)
    masks = np.zeros((n, max_seq_len), dtype=np.float32)
    for i, (ids, mask) in enumerate(zip(rows_ids, rows_mask)):
        t_len = min(max_seq_len, len(ids) - 1)
        if t_len <= 0:
            continue
        inputs[i, :t_len] = ids[:t_len]
        targets[i, :t_len] = ids[1 : t_len + 1]
        masks[i, :t_len] = mask[1 : t_len + 1]
    return _PackedDataset(inputs, targets, masks)


def load_dataset_fast(
    jsonl_path: Path,
    processor: spm.SentencePieceProcessor,
    max_seq_len: int = 128,
    cache_dir: Path | None = None,
) -> object:
    """Load pre-encoded packed arrays from cache, encoding only on a cache miss."""
    jsonl_path = Path(jsonl_path)
    stat = jsonl_path.stat()
    key_text = (
        f"{jsonl_path.resolve()}|{stat.st_mtime_ns}|{stat.st_size}|{max_seq_len}"
        f"|{processor.vocab_size()}"
    )
    key = hashlib.sha1(key_text.encode("utf-8")).hexdigest()[:20]

    cached = _IN_MEMORY_DATASET_CACHE.get(key)
    if cached is not None:
        return cached

    disk_path = None
    if cache_dir is not None:
        cache_dir = Path(cache_dir)
        disk_path = cache_dir / f"stage3_packed_{key}.npz"
        if disk_path.exists():
            try:
                with np.load(disk_path) as data:
                    dataset = _PackedDataset(data["inputs"], data["targets"], data["masks"])
                _IN_MEMORY_DATASET_CACHE[key] = dataset
                return dataset
            except (OSError, ValueError):
                pass  # corrupt cache: rebuild below

    dataset = _build_packed_dataset(jsonl_path, processor, max_seq_len)
    if disk_path is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        tmp_path = disk_path.with_name(disk_path.name + f".{os.getpid()}.tmp")
        with open(tmp_path, "wb") as handle:
            np.savez(handle, inputs=dataset.inputs, targets=dataset.targets, masks=dataset.masks)
        os.replace(tmp_path, disk_path)
    _IN_MEMORY_DATASET_CACHE[key] = dataset
    return dataset


def sample_batch_fast(
    dataset: object,
    indices: np.ndarray,
    seq_len: int,
    device: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return `(inputs [B, T], targets [B, T], target_mask [B, T])` for fixed `indices`."""
    packed: _PackedDataset = dataset  # type: ignore[assignment]
    inputs_t, targets_t, masks_t = packed.staged(device, int(seq_len))
    idx = torch.from_numpy(np.ascontiguousarray(indices, dtype=np.int64)).to(device)
    return (
        inputs_t.index_select(0, idx),
        targets_t.index_select(0, idx),
        masks_t.index_select(0, idx),
    )


# EVOLVE-BLOCK-END
