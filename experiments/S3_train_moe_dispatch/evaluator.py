"""Evaluator for S3-Train-1: SequenceMoELayer forward+backward parity & MPS speed."""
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

from train.stage3_model import SequenceRoutedExpertMLP


def _sync(device: torch.device) -> None:
    if device.type == "mps":
        torch.mps.synchronize()


def _make_layer(device: torch.device, seed: int = 42) -> SequenceRoutedExpertMLP:
    torch.manual_seed(seed)
    layer = SequenceRoutedExpertMLP(
        width=256,
        hidden_size=256,
        expert_count=4,
        top_k=32,
        shared_anchor_units=0,
        qat=True,
    ).to(device)
    return layer


def evaluate(program_path: str) -> dict:
    spec = importlib.util.spec_from_file_location("cand_moe", program_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    layer_ref = _make_layer(device, seed=123)
    layer_cand = _make_layer(device, seed=123)

    torch.manual_seed(999)
    x_base = torch.randn(16, 128, 256, device=device, dtype=torch.float32)
    grad_w = torch.randn_like(x_base)

    # Reference forward + backward
    x_ref = x_base.clone().detach().requires_grad_(True)
    y_ref = layer_ref(x_ref)
    (y_ref * grad_w).sum().backward()

    # Candidate forward + backward
    x_cand = x_base.clone().detach().requires_grad_(True)
    y_cand = mod.fast_moe_forward(layer_cand, x_cand)
    (y_cand * grad_w).sum().backward()

    _sync(device)
    fwd_diff = float((y_ref - y_cand).abs().max().item())
    xgrad_diff = float((x_ref.grad - x_cand.grad).abs().max().item())
    rgrad_diff = float((layer_ref.router.weight.grad - layer_cand.router.weight.grad).abs().max().item())
    ugrad_diff = max(
        float((layer_ref.up[i].weight.grad - layer_cand.up[i].weight.grad).abs().max().item())
        for i in range(4)
    )
    dgrad_diff = max(
        float((layer_ref.down[i].weight.grad - layer_cand.down[i].weight.grad).abs().max().item())
        for i in range(4)
    )
    parity_ok = max(fwd_diff, xgrad_diff, rgrad_diff, ugrad_diff, dgrad_diff) < 1e-3
    if not parity_ok:
        return {
            "combined_score": 0.0,
            "parity_ok": False,
            "fwd_diff": fwd_diff,
            "xgrad_diff": xgrad_diff,
            "rgrad_diff": rgrad_diff,
            "ugrad_diff": ugrad_diff,
            "dgrad_diff": dgrad_diff,
        }

    # Benchmark 6 layers x (forward + backward) on MPS (1 token step = 6 MoE layers)
    layers = [_make_layer(device, seed=10 + i) for i in range(6)]
    x_bench = x_base.clone().detach().requires_grad_(True)

    def _run_6_layers() -> None:
        h = x_bench
        for lyr in layers:
            h = mod.fast_moe_forward(lyr, h)
        (h * grad_w).sum().backward()
        x_bench.grad = None
        for lyr in layers:
            lyr.zero_grad(set_to_none=True)

    # Warmup
    for _ in range(3):
        _run_6_layers()
    _sync(device)

    times_ms = []
    for _ in range(10):
        _sync(device)
        t0 = time.perf_counter()
        _run_6_layers()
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
        "max_grad_diff": max(xgrad_diff, rgrad_diff, ugrad_diff, dgrad_diff),
        "device": device.type,
    }


if __name__ == "__main__":
    target = sys.argv[1] if len(sys.argv) > 1 else str(Path(__file__).with_name("initial_program.py"))
    print(json.dumps(evaluate(target), indent=2))
