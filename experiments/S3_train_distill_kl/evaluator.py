"""Evaluator for S3-Train-3: Masked KL + CE distillation loss parity & MPS speed."""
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

    def _sync(device: torch.device) -> None:
        if device.type == "mps":
            torch.mps.synchronize()

    def _ref_distill_loss(
        student_logits: torch.Tensor,
        teacher_logits: torch.Tensor,
        targets: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        teacher_probs = F.softmax(teacher_logits.detach(), dim=-1)
        teacher_log_probs = F.log_softmax(teacher_logits.detach(), dim=-1)
        student_log_probs = F.log_softmax(student_logits, dim=-1)
        kl_per_token = torch.sum(teacher_probs * (teacher_log_probs - student_log_probs), dim=-1)
        denom = mask.sum().clamp_min(1.0)
        kl_loss = (kl_per_token * mask).sum() / denom

        flat_logits = student_logits.reshape(-1, student_logits.size(-1))
        flat_targets = targets.reshape(-1)
        flat_mask = mask.reshape(-1)
        ce_per_token = F.cross_entropy(flat_logits, flat_targets, reduction="none")
        ce_loss = (ce_per_token * flat_mask).sum() / flat_mask.sum().clamp_min(1.0)
        return 0.5 * kl_loss + 0.5 * ce_loss

    try:
        spec = importlib.util.spec_from_file_location("cand_kl", program_path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
        torch.manual_seed(2026)
        B, T, V = 16, 128, 1024
        s_base = torch.randn(B, T, V, device=device, dtype=torch.float32)
        t_logits = torch.randn(B, T, V, device=device, dtype=torch.float32)
        targets = torch.randint(0, V, (B, T), device=device, dtype=torch.long)
        mask = (torch.rand(B, T, device=device) < 0.30).to(torch.float32)

        s_ref = s_base.clone().detach().requires_grad_(True)
        loss_ref = _ref_distill_loss(s_ref, t_logits, targets, mask)
        loss_ref.backward()

        s_cand = s_base.clone().detach().requires_grad_(True)
        loss_cand = mod.fast_distill_loss(s_cand, t_logits, targets, mask)
        loss_cand.backward()

        zero_mask = torch.zeros_like(mask)
        s_z = s_base.clone().detach().requires_grad_(True)
        loss_z = mod.fast_distill_loss(s_z, t_logits, targets, zero_mask)
        loss_z.backward()

        _sync(device)
        loss_diff = float(abs(loss_ref.item() - loss_cand.item()))
        grad_diff = float((s_ref.grad - s_cand.grad).abs().max().item())
        zero_ok = float(loss_z.item()) == 0.0 and float(s_z.grad.abs().max().item()) == 0.0
        parity_ok = loss_diff < 1e-4 and grad_diff < 1e-4 and zero_ok
        if not parity_ok:
            return {
                "combined_score": 0.0,
                "parity_ok": 0.0,
                "loss_diff": loss_diff,
                "grad_diff": grad_diff,
                "zero_ok": float(zero_ok),
            }

        s_bench = s_base.clone().detach().requires_grad_(True)
        for _ in range(5):
            loss = mod.fast_distill_loss(s_bench, t_logits, targets, mask)
            loss.backward()
            s_bench.grad = None
        _sync(device)

        times_ms = []
        for _ in range(20):
            _sync(device)
            t0 = time.perf_counter()
            loss = mod.fast_distill_loss(s_bench, t_logits, targets, mask)
            loss.backward()
            s_bench.grad = None
            _sync(device)
            times_ms.append((time.perf_counter() - t0) * 1000.0)
        times_ms.sort()
        med_ms = times_ms[len(times_ms) // 2]
        return {
            "combined_score": float(round(100.0 / max(med_ms, 1e-4), 4)),
            "parity_ok": 1.0,
            "median_ms": float(round(med_ms, 3)),
            "loss_diff": loss_diff,
            "grad_diff": grad_diff,
            "artifacts": {"device": device.type, "median_ms": round(med_ms, 3)},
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
