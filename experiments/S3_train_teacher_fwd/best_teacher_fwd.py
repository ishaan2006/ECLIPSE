"""Seed for S3-Train-TeacherFwd: Frozen 23M teacher forward pass during student distillation."""
from __future__ import annotations

import torch


# EVOLVE-BLOCK-START
def fast_teacher_forward(teacher: torch.nn.Module, inp: torch.Tensor) -> torch.Tensor:
    """Drop-in replacement for `with torch.no_grad(): teacher(inp)` returning float32 logits."""
    with torch.inference_mode(), torch.amp.autocast(
        device_type=inp.device.type, dtype=torch.float16
    ):
        logits = teacher(inp)
    return logits.float()


# EVOLVE-BLOCK-END
