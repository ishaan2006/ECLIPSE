"""Seed for S3-Train-TeacherFwd: Frozen 23M teacher forward pass during student distillation."""
from __future__ import annotations

import torch


# EVOLVE-BLOCK-START
def fast_teacher_forward(teacher: torch.nn.Module, inp: torch.Tensor) -> torch.Tensor:
    """Drop-in replacement for `with torch.no_grad(): teacher(inp)` returning float32 logits."""
    with torch.no_grad():
        return teacher(inp)


# EVOLVE-BLOCK-END
