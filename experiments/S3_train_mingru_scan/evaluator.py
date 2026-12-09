"""Evaluator for S3-Train-2: SequenceMinGRULayer forward+backward parity & MPS speed."""
from __future__ import annotations

import importlib.util
import json
import sys
import time
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from train.stage3_model import SequenceMinGRULayer


def _sync(device: torch.device) -> None:
    if device.type == "mps":
        torch.mps.synchronize()


def _make_layer(device: torch.device, seed: int = 42) -> SequenceMinGRULayer:
    torch.manual_seed(seed)
    return SequenceMinGRULayer(width=256, qat=True).to(device)


def evaluate(program_path: str) -> dict:
    spec = importlib.util.spec_from_file_location("cand_mingru", program_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    layer_ref = _make_layer(device, seed=123)
    layer_cand = _make_layer(device, seed=123)

    torch.manual_seed(777)
    x_base = torch.randn(16, 128, 256, device=device, dtype=torch.float32)
    grad_w = torch.randn_like(x_base)

    x_ref = x_base.clone().detach().requires_grad_(True)
    y_ref = layer_ref(x_ref)
    (y_ref * grad_w).sum().backward()

    x_cand = x_base.clone().detach().requires_grad_(True)
    y_cand = mod.fast_mingru_forward(layer_cand, x_cand)
    (y_cand * grad_w).sum().backward()

    _sync(device)
    fwd_diff = float((y_ref - y_cand).abs().max().item())
    xgrad_diff = float((x_ref.grad - x_cand.grad).abs().max().item())
    ggrad_diff = float((layer_ref.gate_proj.weight.grad - layer_cand.gate_proj.weight.grad).abs().max().item())
    cgrad_diff = float((layer_ref.cand_proj.weight.grad - layer_cand.cand_proj.weight.grad).abs().max().item())
    parity_ok = max(fwd_diff, xgrad_diff, ggrad_diff, cgrad_diff) < 1e-3
    if not parity_ok:
        return {
            "combined_score": 0.0,
            "parity_ok": False,
            "fwd_diff": fwd_diff,
            "xgrad_diff": xgrad_diff,
            "ggrad_diff": ggrad_diff,
            "cgrad_diff": cgrad_diff,
        }

    # Benchmark 5 minGRU layers x (forward + backward) on MPS
    layers = [_make_layer(device, seed=20 + i) for i in range(5)]
    x_bench = x_base.clone().detach().requires_grad_(True)

    def _run_5_layers() -> None:
        h = x_bench
        for lyr in layers:
            h = mod.fast_mingru_forward(lyr, h)
        (h * grad_w).sum().backward()
        x_bench.grad = None
        for lyr in layers:
            lyr.zero_grad(set_to_none=True)

    for _ in range(2):
        _run_5_layers()
    _sync(device)

    times_ms = []
    for _ in range(6):
        _sync(device)
        t0 = time.perf_counter()
        _run_5_layers()
        _sync(device)
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    times_ms.sort()
    med_ms = times_ms[len(times_ms) // 2]
    return {
        "combined_score": round(1000.0 / max(med_ms, 1e-4), 4),
        "parity_ok": True,
        "median_ms": round(med_ms, 2),
        "min_ms": round(times_ms[0], 2),
        "max_ms": round(times_ms[-1], 2),
        "fwd_diff": fwd_diff,
        "max_grad_diff": max(xgrad_diff, ggrad_diff, cgrad_diff),
        "device": device.type,
    }


if __name__ == "__main__":
    target = sys.argv[1] if len(sys.argv) > 1 else str(Path(__file__).with_name("initial_program.py"))
    print(json.dumps(evaluate(target), indent=2))
