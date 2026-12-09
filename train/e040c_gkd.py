"""E040c on-policy GKD pieces: per-position reverse KL and the on/off-policy row mix (host-only helpers).

Reverse KL is KL(student || teacher) per position, computed from the full vocabulary logits with an explicit
max-shifted log-softmax. The teacher is detached: gradients flow only into the student.
The mix picks, for each batch, exactly round(lambda * batch) on-policy rows and the rest off-policy rows.
"""

from __future__ import annotations

import random
from collections.abc import Sequence

import torch

ON_POLICY_SOURCE = "on_policy"
OFF_POLICY_SOURCE = "off_policy"


def stable_log_softmax(logits: torch.Tensor) -> torch.Tensor:
    """log softmax over the last dimension, shifting by the per-position maximum first."""
    maximum_per_position = logits.max(dim=-1, keepdim=True).values
    shifted_logits = logits - maximum_per_position
    log_normalizer = torch.log(torch.exp(shifted_logits).sum(dim=-1, keepdim=True))
    return shifted_logits - log_normalizer


def per_position_reverse_kl_student_to_teacher(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
) -> torch.Tensor:
    """KL(student || teacher) at every position; shape is the logits shape without the last (vocab) dimension."""
    if student_logits.shape != teacher_logits.shape:
        raise ValueError(
            f"student and teacher logits must have the same shape, got {tuple(student_logits.shape)} "
            f"and {tuple(teacher_logits.shape)}"
        )
    detached_teacher_logits = teacher_logits.detach()
    student_log_probabilities = stable_log_softmax(student_logits)
    teacher_log_probabilities = stable_log_softmax(detached_teacher_logits)
    student_probabilities = student_log_probabilities.exp()
    return (student_probabilities * (student_log_probabilities - teacher_log_probabilities)).sum(dim=-1)


def mix_on_policy_and_off_policy_rows(
    on_policy_row_ids: Sequence[str],
    off_policy_row_ids: Sequence[str],
    batch_size_rows: int,
    lambda_on_policy: float,
    seed: int,
) -> list[tuple[str, str]]:
    """Return a seeded, shuffled batch of (source, row_id) pairs with exactly lambda * batch_size on-policy rows."""
    if batch_size_rows < 1:
        raise ValueError(f"batch_size_rows must be at least 1, got {batch_size_rows}")
    if not 0.0 <= lambda_on_policy <= 1.0:
        raise ValueError(f"lambda_on_policy must be in [0, 1], got {lambda_on_policy}")
    exact_on_policy_count = lambda_on_policy * batch_size_rows
    on_policy_count = round(exact_on_policy_count)
    if abs(exact_on_policy_count - on_policy_count) > 1e-9:
        raise ValueError(
            f"lambda_on_policy * batch_size_rows must be a whole number of rows, got {exact_on_policy_count}"
        )
    off_policy_count = batch_size_rows - on_policy_count
    if len(on_policy_row_ids) < on_policy_count:
        raise ValueError(f"need {on_policy_count} on-policy rows, pool has {len(on_policy_row_ids)}")
    if len(off_policy_row_ids) < off_policy_count:
        raise ValueError(f"need {off_policy_count} off-policy rows, pool has {len(off_policy_row_ids)}")
    generator = random.Random(seed)
    batch = [(ON_POLICY_SOURCE, row_id) for row_id in generator.sample(list(on_policy_row_ids), on_policy_count)]
    batch += [(OFF_POLICY_SOURCE, row_id) for row_id in generator.sample(list(off_policy_row_ids), off_policy_count)]
    generator.shuffle(batch)
    return batch
