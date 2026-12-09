"""Evaluator for S3-Train-TeacherFwd: Frozen 23M teacher forward parity & MPS speed."""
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

    import torch
    import torch.nn.functional as F

    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    _sys_before = list(sys.path)
    sys.path.insert(0, str(REPO_ROOT / "third_party/llama2.c"))
    from model import ModelArgs, Transformer

    sys.path[:] = _sys_before
    from train.finetune_stage3_teacher_chat import TeacherSequenceWrapper
    from train.train_stage3_teacher import MODEL_ARGUMENTS

    try:
        spec = importlib.util.spec_from_file_location("cand_tfwd", program_path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        device = "mps" if torch.backends.mps.is_available() else "cpu"
        torch.manual_seed(42)
        base = Transformer(ModelArgs(**MODEL_ARGUMENTS)).to(device)
        base.eval()
        teacher = TeacherSequenceWrapper(base).to(device)
        teacher.eval()

        inp = torch.randint(0, 1024, (16, 128), device=device, dtype=torch.long)

        with torch.no_grad():
            ref_logits = teacher(inp)
        cand_logits = mod.fast_teacher_forward(teacher, inp)
        if device == "mps":
            torch.mps.synchronize()

        # Check distribution parity (KL divergence between ref & cand teacher probs < 1e-4)
        ref_lp = F.log_softmax(ref_logits.float(), dim=-1)
        cand_lp = F.log_softmax(cand_logits.float(), dim=-1)
        kl = float((ref_lp.exp() * (ref_lp - cand_lp)).sum(dim=-1).mean().item())
        dtype_ok = cand_logits.dtype == torch.float32
        if not (kl < 1e-4 and dtype_ok):
            return {"combined_score": 0.0, "parity_ok": 0.0, "kl": kl, "dtype": str(cand_logits.dtype)}

        for _ in range(3):
            _ = mod.fast_teacher_forward(teacher, inp)
        if device == "mps":
            torch.mps.synchronize()

        times_ms = []
        for _ in range(10):
            if device == "mps":
                torch.mps.synchronize()
            t0 = time.perf_counter()
            _ = mod.fast_teacher_forward(teacher, inp)
            if device == "mps":
                torch.mps.synchronize()
            times_ms.append((time.perf_counter() - t0) * 1000.0)
        times_ms.sort()
        med_ms = times_ms[len(times_ms) // 2]
        return {
            "combined_score": float(round(1000.0 / max(med_ms, 1e-2), 4)),
            "parity_ok": 1.0,
            "median_ms": float(round(med_ms, 2)),
            "kl": float(round(kl, 7)),
            "artifacts": {"median_ms": round(med_ms, 2), "kl": round(kl, 7), "device": device},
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
