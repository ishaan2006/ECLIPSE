"""Evaluator for S3-Train-Eval: evaluate_bot_token_loss parity & MPS speed."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
VENV_PYTHON = REPO_ROOT / ".venv" / "bin" / "python"


def _evaluate_in_process(program_path: str) -> dict:
    import importlib.util
    import time

    import sentencepiece as spm
    import torch

    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    from train.stage3_dataset import DEFAULT_TOKENIZER_PATH, evaluate_bot_token_loss, load_encoded_chat_jsonl
    from train.stage3_model import Stage3Config, Stage3LanguageModel

    try:
        spec = importlib.util.spec_from_file_location("cand_eval", program_path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        device = "mps" if torch.backends.mps.is_available() else "cpu"
        sp = spm.SentencePieceProcessor(model_file=str(DEFAULT_TOKENIZER_PATH))
        eval_examples = load_encoded_chat_jsonl(
            REPO_ROOT / "datasets/stage3_chat/eval/calc_45tok.jsonl", sp, max_seq_len=128
        )[:64]

        torch.manual_seed(42)
        cfg = Stage3Config(
            vocab_size=1024,
            width=256,
            num_layers=6,
            layer_types=("mingru", "mingru", "mingru", "attn", "mingru", "mingru"),
            kv_dim=64,
            expert_hidden=256,
            expert_count=4,
            top_k_mask=32,
            qat=True,
            max_seq_len=128,
        )
        model = Stage3LanguageModel(cfg).to(device)

        ref_loss = evaluate_bot_token_loss(model, eval_examples, seq_len=128, device=device)
        cand_loss = mod.fast_evaluate_bot_token_loss(model, eval_examples, seq_len=128, device=device)
        if device == "mps":
            torch.mps.synchronize()

        loss_diff = abs(ref_loss - cand_loss)
        if loss_diff >= 1e-4 or not model.training:
            return {
                "combined_score": 0.0,
                "parity_ok": 0.0,
                "loss_diff": loss_diff,
                "training_mode": float(model.training),
            }

        # Warmup + 3 timed runs
        _ = mod.fast_evaluate_bot_token_loss(model, eval_examples, seq_len=128, device=device)
        if device == "mps":
            torch.mps.synchronize()

        times_ms = []
        for _ in range(3):
            if device == "mps":
                torch.mps.synchronize()
            t0 = time.perf_counter()
            _ = mod.fast_evaluate_bot_token_loss(model, eval_examples, seq_len=128, device=device)
            if device == "mps":
                torch.mps.synchronize()
            times_ms.append((time.perf_counter() - t0) * 1000.0)
        times_ms.sort()
        med_ms = times_ms[1]
        return {
            "combined_score": float(round(10000.0 / max(med_ms, 1e-2), 4)),
            "parity_ok": 1.0,
            "median_ms": float(round(med_ms, 2)),
            "loss_diff": float(loss_diff),
            "artifacts": {"median_ms": round(med_ms, 2), "device": device, "loss_diff": loss_diff},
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
