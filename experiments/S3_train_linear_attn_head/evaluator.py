"""Evaluator for S3-Train-LinearAttnHead: Attention + Class-Factored Head parity & MPS speed."""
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

    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    from train.stage3_model import ClassFactoredHead, SequenceCausalAttentionLayer

    try:
        spec = importlib.util.spec_from_file_location("cand_lah", program_path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
        torch.manual_seed(42)
        attn_ref = SequenceCausalAttentionLayer(width=256, kv_dim=64, qat=True).to(device)
        head_ref = ClassFactoredHead(input_size=256, qat=True).to(device)
        torch.manual_seed(42)
        attn_cand = SequenceCausalAttentionLayer(width=256, kv_dim=64, qat=True).to(device)
        head_cand = ClassFactoredHead(input_size=256, qat=True).to(device)

        torch.manual_seed(123)
        x_base = torch.randn(16, 128, 256, device=device, dtype=torch.float32)
        grad_w = torch.randn(16, 128, 1024, device=device, dtype=torch.float32)

        x_ref = x_base.clone().detach().requires_grad_(True)
        y_ref = head_ref(attn_ref(x_ref))
        (y_ref * grad_w).sum().backward()

        x_cand = x_base.clone().detach().requires_grad_(True)
        y_cand = mod.fast_head_forward(head_cand, mod.fast_attn_forward(attn_cand, x_cand))
        (y_cand * grad_w).sum().backward()

        if device.type == "mps":
            torch.mps.synchronize()

        fwd_diff = float((y_ref - y_cand).abs().max().item())
        xgrad_diff = float((x_ref.grad - x_cand.grad).abs().max().item())
        pgrad_diff = max(
            float((p1.grad - p2.grad).abs().max().item())
            for p1, p2 in zip(
                list(attn_ref.parameters()) + list(head_ref.parameters()),
                list(attn_cand.parameters()) + list(head_cand.parameters()),
            )
        )
        if max(fwd_diff, xgrad_diff, pgrad_diff) >= 1e-3:
            return {
                "combined_score": 0.0,
                "parity_ok": 0.0,
                "fwd_diff": fwd_diff,
                "xgrad_diff": xgrad_diff,
                "pgrad_diff": pgrad_diff,
            }

        x_b = x_base.clone().detach().requires_grad_(True)
        for _ in range(3):
            y = mod.fast_head_forward(head_cand, mod.fast_attn_forward(attn_cand, x_b))
            (y * grad_w).sum().backward()
            x_b.grad = None
            attn_cand.zero_grad(set_to_none=True)
            head_cand.zero_grad(set_to_none=True)
        if device.type == "mps":
            torch.mps.synchronize()

        times_ms = []
        for _ in range(15):
            if device.type == "mps":
                torch.mps.synchronize()
            t0 = time.perf_counter()
            y = mod.fast_head_forward(head_cand, mod.fast_attn_forward(attn_cand, x_b))
            (y * grad_w).sum().backward()
            x_b.grad = None
            attn_cand.zero_grad(set_to_none=True)
            head_cand.zero_grad(set_to_none=True)
            if device.type == "mps":
                torch.mps.synchronize()
            times_ms.append((time.perf_counter() - t0) * 1000.0)
        times_ms.sort()
        med_ms = times_ms[len(times_ms) // 2]
        return {
            "combined_score": float(round(1000.0 / max(med_ms, 1e-3), 4)),
            "parity_ok": 1.0,
            "median_ms": float(round(med_ms, 2)),
            "fwd_diff": fwd_diff,
            "max_grad_diff": max(xgrad_diff, pgrad_diff),
            "artifacts": {"median_ms": round(med_ms, 2), "device": device.type},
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
