"""Evaluator for S3-Train-4: Dataset encoding + batch sampling parity & speed."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
VENV_PYTHON = REPO_ROOT / ".venv" / "bin" / "python"


def _evaluate_in_process(program_path: str) -> dict:
    import importlib.util
    import shutil
    import time

    import numpy as np
    import sentencepiece as spm
    import torch

    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    from train.stage3_dataset import DEFAULT_TOKENIZER_PATH, load_encoded_chat_jsonl

    work_dir = REPO_ROOT / "build" / "S3_train_dataset_batch" / "eval_tmp"
    work_dir.mkdir(parents=True, exist_ok=True)
    slice_jsonl = work_dir / "train_slice_2000.jsonl"
    src_jsonl = REPO_ROOT / "datasets" / "stage3_tool_train" / "train_v1.jsonl"
    if not slice_jsonl.exists():
        with src_jsonl.open("r", encoding="utf-8") as fin, slice_jsonl.open("w", encoding="utf-8") as fout:
            for i, line in enumerate(fin):
                if i >= 2000:
                    break
                fout.write(line)

    try:
        spec = importlib.util.spec_from_file_location("cand_ds", program_path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        sp = spm.SentencePieceProcessor(model_file=str(DEFAULT_TOKENIZER_PATH))
        device = "mps" if torch.backends.mps.is_available() else "cpu"

        ref_examples = load_encoded_chat_jsonl(slice_jsonl, sp, max_seq_len=128)
        cache_dir = work_dir / "cand_cache"
        if cache_dir.exists():
            shutil.rmtree(cache_dir)
        cache_dir.mkdir(parents=True, exist_ok=True)

        t0 = time.perf_counter()
        mod.load_dataset_fast(slice_jsonl, sp, max_seq_len=128, cache_dir=cache_dir)
        load_cold_ms = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        cand_ds2 = mod.load_dataset_fast(slice_jsonl, sp, max_seq_len=128, cache_dir=cache_dir)
        load_warm_ms = (time.perf_counter() - t1) * 1000.0

        rng = np.random.default_rng(12345)
        batch_indices = [rng.integers(0, len(ref_examples), size=16) for _ in range(100)]

        # Exact parity check on 20 batches (inputs, targets, masks)
        for idx_arr in batch_indices[:20]:
            ref_in = np.full((16, 128), 2, dtype=np.int64)
            ref_tgt = np.full((16, 128), 2, dtype=np.int64)
            ref_msk = np.zeros((16, 128), dtype=np.float32)
            for b_i, ex_i in enumerate(idx_arr):
                ex = ref_examples[int(ex_i)]
                t_len = min(128, len(ex.token_ids) - 1)
                if t_len > 0:
                    ref_in[b_i, :t_len] = ex.token_ids[:t_len]
                    ref_tgt[b_i, :t_len] = ex.token_ids[1 : t_len + 1]
                    ref_msk[b_i, :t_len] = ex.loss_mask[1 : t_len + 1]

            c_in, c_tgt, c_msk = mod.sample_batch_fast(cand_ds2, idx_arr, 128, device)
            if (
                not np.array_equal(c_in.cpu().numpy(), ref_in)
                or not np.array_equal(c_tgt.cpu().numpy(), ref_tgt)
                or not np.allclose(c_msk.cpu().numpy(), ref_msk, atol=1e-6)
            ):
                return {"combined_score": 0.0, "parity_ok": 0.0, "error": "batch mismatch"}

        # Benchmark 200 batch samples on device
        t2 = time.perf_counter()
        for idx_arr in batch_indices * 2:
            _ = mod.sample_batch_fast(cand_ds2, idx_arr, 128, device)
        if device == "mps":
            torch.mps.synchronize()
        batch_200_ms = (time.perf_counter() - t2) * 1000.0

        # Score prioritizes fast warm load + fast 200-batch sampling
        total_ms = load_warm_ms + batch_200_ms
        return {
            "combined_score": float(round(10000.0 / max(total_ms, 1e-3), 4)),
            "parity_ok": 1.0,
            "load_cold_ms": float(round(load_cold_ms, 1)),
            "load_warm_ms": float(round(load_warm_ms, 1)),
            "batch_200_ms": float(round(batch_200_ms, 1)),
            "artifacts": {
                "load_cold_ms": round(load_cold_ms, 1),
                "load_warm_ms": round(load_warm_ms, 1),
                "batch_200_ms": round(batch_200_ms, 1),
                "device": device,
            },
        }
    except Exception as exc:  # noqa: BLE001
        return {"combined_score": 0.0, "parity_ok": 0.0, "error": str(exc)}


def evaluate(program_path: str) -> dict:
    proc = subprocess.run(
        [str(VENV_PYTHON), str(Path(__file__).resolve()), "--worker", str(program_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        return {"combined_score": 0.0, "parity_ok": 0.0, "error": (proc.stderr + proc.stdout)[-1000:]}
    return json.loads(proc.stdout)


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "--worker":
        print(json.dumps(_evaluate_in_process(sys.argv[2])))
    else:
        target = sys.argv[1] if len(sys.argv) > 1 else str(Path(__file__).with_name("initial_program.py"))
        print(json.dumps(evaluate(target), indent=2))
