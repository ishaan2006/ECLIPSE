"""R37 error-gated loss preview: per-target breakdown of the E040 objective in train/e040_loss.py [host].

Read-only. Given the same per-token inputs the trainer's error_gated_objective takes, it reports for every target:
the base loss, the unmasked flag, the wrong-argmax flag, the per-token cross-entropy, the gated flag, and each
target's contribution to the base term and to the weighted gated term. It also reconstructs the trainer total from
the same elementwise tensors with the same reduction order and checks it bit-for-bit against the trainer's own call.

No optimizer step, no backward pass, no in-place write to any input, and no random-number draw. Parameters of any
model that produced the logits are never touched by this module.

Denominators (kept separate, as declared in train/e040_loss.py):
- base term   = sum(loss_mask * base_loss) / (number of unmasked tokens)
- gated term  = sum(gated * cross_entropy) / (number of gated tokens), gated = loss_mask * (argmax != target);
                exactly 0.0 when there are no gated tokens, and the zero denominator is reported as 0 rows
- total       = base term + lambda * gated term

CLI (synthetic or owner-approved fixtures only):
    python -m tools.ffn_observatory.research.error_gated_loss_preview --fixture FIXTURE.json [--out REPORT.json]
where FIXTURE.json has keys student_logits (2-D list), target_token_ids, base_loss_per_token, loss_mask,
gated_coefficient_lambda.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import torch

from train.e040_loss import error_gated_objective

LABEL_HOST = "[host]"


def _validate_preview_inputs(student_logits: torch.Tensor, gated_coefficient_lambda: float) -> None:
    # Shape, index, mask and lambda checks are performed by the trainer call itself; this guards only what the
    # trainer does not check: the logits must be a tensor with a non-empty vocabulary axis.
    if not isinstance(student_logits, torch.Tensor):
        raise TypeError(f"student_logits must be a torch.Tensor, got {type(student_logits).__name__}")
    if student_logits.ndim == 2 and student_logits.shape[1] == 0:
        raise ValueError("student_logits must have a non-empty vocabulary axis")
    if isinstance(gated_coefficient_lambda, bool) or not isinstance(gated_coefficient_lambda, (int, float)):
        raise TypeError(f"gated_coefficient_lambda must be a real number, got {gated_coefficient_lambda!r}")


def preview_error_gated_loss(
    student_logits: torch.Tensor,
    target_token_ids: torch.Tensor,
    base_loss_per_token: torch.Tensor,
    loss_mask: torch.Tensor,
    gated_coefficient_lambda: float,
) -> dict[str, Any]:
    """Return per-target rows and a summary whose reconstruction is checked against the trainer objective.

    Raises ValueError for invalid inputs (delegated to the trainer call) and RuntimeError if the reconstruction
    differs from the trainer's result in any component.
    """
    _validate_preview_inputs(student_logits, gated_coefficient_lambda)
    with torch.no_grad():
        logits = student_logits.detach()
        targets = target_token_ids.detach()
        base_losses = base_loss_per_token.detach()
        mask = loss_mask.detach()

        # Trainer call first: it validates every input and is the reference the reconstruction must equal.
        trainer_result = error_gated_objective(
            student_logits=logits,
            target_token_ids=targets,
            base_loss_per_token=base_losses,
            loss_mask=mask,
            gated_coefficient_lambda=gated_coefficient_lambda,
        )

        # Reconstruction: the same elementwise tensors and reduction order as train/e040_loss.py.
        unmasked = mask.to(logits.dtype)
        unmasked_token_count = int(unmasked.sum().item())
        per_token_cross_entropy = torch.nn.functional.cross_entropy(logits, targets, reduction="none")
        argmax_token_ids = logits.argmax(dim=-1)
        wrong_argmax = (argmax_token_ids != targets).to(logits.dtype)
        gated = unmasked * wrong_argmax
        gated_token_count = int(gated.sum().item())

        masked_base_loss = unmasked * base_losses
        reconstructed_base_term = masked_base_loss.sum() / unmasked_token_count
        if gated_token_count == 0:
            reconstructed_gated_term = logits.new_zeros(())
        else:
            reconstructed_gated_term = (gated * per_token_cross_entropy).sum() / gated_token_count
        reconstructed_weighted_gated_term = gated_coefficient_lambda * reconstructed_gated_term
        reconstructed_total = reconstructed_base_term + reconstructed_weighted_gated_term

        components_match = (
            torch.equal(reconstructed_base_term, trainer_result["base_term"])
            and torch.equal(reconstructed_gated_term, trainer_result["gated_term"])
            and torch.equal(reconstructed_total, trainer_result["total"])
            and unmasked_token_count == trainer_result["unmasked_token_count"]
            and gated_token_count == trainer_result["gated_token_count"]
        )
        if not components_match:
            raise RuntimeError(
                "R37 reconstruction diverged from train/e040_loss.py: "
                f"reconstructed_total={float(reconstructed_total)} trainer_total={float(trainer_result['total'])}"
            )

        # Per-target display contributions. Their float sum may differ from the trainer total in the last bits
        # because the reduction order differs; that difference is reported, not hidden.
        rows: list[dict[str, Any]] = []
        for target_index in range(logits.shape[0]):
            is_unmasked = int(mask[target_index].item())
            is_gated = int(gated[target_index].item())
            base_contribution = float(masked_base_loss[target_index].item()) / unmasked_token_count
            if gated_token_count == 0:
                gated_contribution = 0.0
            else:
                gated_value = float((gated[target_index] * per_token_cross_entropy[target_index]).item())
                gated_contribution = gated_coefficient_lambda * gated_value / gated_token_count
            rows.append(
                {
                    "target_index": target_index,
                    "target_token_id": int(targets[target_index].item()),
                    "argmax_token_id": int(argmax_token_ids[target_index].item()),
                    "loss_mask": is_unmasked,
                    "base_loss": float(base_losses[target_index].item()),
                    "base_loss_counted": float(masked_base_loss[target_index].item()),
                    "is_wrong_argmax": bool(wrong_argmax[target_index].item() > 0),
                    "gated_mask": is_gated,
                    "cross_entropy": float(per_token_cross_entropy[target_index].item()),
                    "base_contribution": base_contribution,
                    "gated_contribution": gated_contribution,
                    "total_contribution": base_contribution + gated_contribution,
                }
            )

    row_sum_total = sum(row["total_contribution"] for row in rows)
    trainer_total = float(trainer_result["total"].item())
    return {
        "label": LABEL_HOST,
        "rows": rows,
        "summary": {
            "gated_coefficient_lambda": float(gated_coefficient_lambda),
            "target_count": int(logits.shape[0]),
            "base_denominator_unmasked_token_count": unmasked_token_count,
            "gated_denominator_wrong_unmasked_token_count": gated_token_count,
            "gated_term_is_empty_subset_zero": gated_token_count == 0,
            "base_term": float(reconstructed_base_term.item()),
            "gated_term_unweighted": float(reconstructed_gated_term.item()),
            "gated_term_weighted": float(reconstructed_weighted_gated_term.item()),
            "total": float(reconstructed_total.item()),
            "trainer_total": trainer_total,
            "reconstruction_matches_trainer_bit_for_bit": bool(components_match),
            "row_sum_total": row_sum_total,
            "row_sum_minus_trainer_total_float_order_only": row_sum_total - trainer_total,
        },
    }


def _load_fixture(fixture_path: Path) -> dict[str, Any]:
    with fixture_path.open(encoding="utf-8") as handle:
        fixture = json.load(handle)
    required = ("student_logits", "target_token_ids", "base_loss_per_token", "loss_mask", "gated_coefficient_lambda")
    missing = [key for key in required if key not in fixture]
    if missing:
        raise ValueError(f"fixture {fixture_path} is missing keys: {missing}")
    return fixture


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="R37: per-target error-gated loss preview (read-only, [host]).")
    parser.add_argument("--fixture", type=Path, required=True, help="JSON with the five trainer inputs")
    parser.add_argument("--out", type=Path, default=None, help="optional JSON report path")
    arguments = parser.parse_args(argv)
    fixture = _load_fixture(arguments.fixture)
    report = preview_error_gated_loss(
        student_logits=torch.tensor(fixture["student_logits"], dtype=torch.float32),
        target_token_ids=torch.tensor(fixture["target_token_ids"], dtype=torch.long),
        base_loss_per_token=torch.tensor(fixture["base_loss_per_token"], dtype=torch.float32),
        loss_mask=torch.tensor(fixture["loss_mask"], dtype=torch.float32),
        gated_coefficient_lambda=float(fixture["gated_coefficient_lambda"]),
    )
    text = json.dumps(report, indent=2, sort_keys=True)
    if arguments.out is not None:
        arguments.out.write_text(text + "\n", encoding="utf-8")
    sys.stdout.write(text + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
