"""R37 error-gated loss preview tests. All fixtures are synthetic and hand-built.

Expected values are computed here from closed forms (math.log over hand-chosen logits), not by the implementation.
"""

from __future__ import annotations

import json
import math

import pytest
import torch

import tools.ffn_observatory.research.error_gated_loss_preview as preview_module
from tools.ffn_observatory.research.error_gated_loss_preview import main, preview_error_gated_loss
from train.e040_loss import error_gated_objective


def _hand_built_batch():
    # Vocabulary of 3. Row 0 correct (argmax 0 = target 0). Row 1 wrong (argmax 1, target 0).
    # Row 2 correct (argmax 2 = target 2). Row 3 wrong but masked out, with a huge base loss that must be ignored.
    logits = torch.tensor(
        [
            [2.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 3.0],
            [0.0, 5.0, 0.0],
        ],
        dtype=torch.float32,
    )
    targets = torch.tensor([0, 0, 2, 0], dtype=torch.long)
    base_loss = torch.tensor([0.0, 1.0, 2.0, 99.0], dtype=torch.float32)  # row 0 has a REAL zero base loss
    mask = torch.tensor([1.0, 1.0, 1.0, 0.0], dtype=torch.float32)
    return logits, targets, base_loss, mask


def _closed_form_cross_entropy(logit_row: list[float], target: int) -> float:
    return math.log(sum(math.exp(value) for value in logit_row)) - logit_row[target]


def test_hand_built_batch_matches_closed_form_terms_and_separate_denominators():
    logits, targets, base_loss, mask = _hand_built_batch()
    report = preview_error_gated_loss(logits, targets, base_loss, mask, gated_coefficient_lambda=0.5)
    summary = report["summary"]

    # Closed form: unmasked rows are 0,1,2 (count 3); base term = (0 + 1 + 2) / 3, NOT (0+1+2+99)/4 and NOT /4.
    assert summary["base_denominator_unmasked_token_count"] == 3
    assert summary["base_term"] == pytest.approx(1.0, rel=1e-6)
    # Only row 1 is unmasked and wrong (row 3 is wrong but masked): gated denominator is 1.
    assert summary["gated_denominator_wrong_unmasked_token_count"] == 1
    expected_gated = _closed_form_cross_entropy([0.0, 1.0, 0.0], 0)  # = log(2 + e)
    assert summary["gated_term_unweighted"] == pytest.approx(expected_gated, rel=1e-6)
    assert summary["total"] == pytest.approx(1.0 + 0.5 * expected_gated, rel=1e-6)


def test_per_target_rows_show_mask_argmax_and_contributions():
    logits, targets, base_loss, mask = _hand_built_batch()
    report = preview_error_gated_loss(logits, targets, base_loss, mask, gated_coefficient_lambda=0.5)
    rows = report["rows"]
    assert [row["is_wrong_argmax"] for row in rows] == [False, True, False, True]
    assert [row["gated_mask"] for row in rows] == [0, 1, 0, 0]  # row 3 wrong but masked -> not gated
    assert [row["loss_mask"] for row in rows] == [1, 1, 1, 0]
    # Real zero base loss on an unmasked row is counted as a 0.0 contribution, not as missing.
    assert rows[0]["base_contribution"] == 0.0
    assert rows[0]["loss_mask"] == 1
    # Masked row contributes nothing to the base term despite base loss 99.0.
    assert rows[3]["base_contribution"] == 0.0
    assert rows[3]["base_loss_counted"] == 0.0
    assert rows[3]["base_loss"] == pytest.approx(99.0)
    assert rows[1]["gated_contribution"] == pytest.approx(0.5 * _closed_form_cross_entropy([0.0, 1.0, 0.0], 0), rel=1e-6)
    assert rows[1]["base_contribution"] == pytest.approx(1.0 / 3.0, rel=1e-6)


def test_row_contributions_sum_to_total_within_float_order_tolerance():
    logits, targets, base_loss, mask = _hand_built_batch()
    report = preview_error_gated_loss(logits, targets, base_loss, mask, gated_coefficient_lambda=0.5)
    assert report["summary"]["row_sum_total"] == pytest.approx(report["summary"]["trainer_total"], abs=1e-6)


def test_reconstruction_matches_trainer_bit_for_bit():
    logits, targets, base_loss, mask = _hand_built_batch()
    report = preview_error_gated_loss(logits, targets, base_loss, mask, gated_coefficient_lambda=0.5)
    summary = report["summary"]
    assert summary["reconstruction_matches_trainer_bit_for_bit"] is True
    trainer = error_gated_objective(logits, targets, base_loss, mask, 0.5)
    assert summary["total"] == float(trainer["total"].item())
    assert summary["trainer_total"] == float(trainer["total"].item())


def test_seeded_random_batches_reconstruct_trainer_exactly_for_several_masks_and_lambdas():
    generator = torch.Generator().manual_seed(1234)
    for lambda_value in (0.0, 0.25, 2.0):
        logits = torch.randn(17, 11, generator=generator)
        targets = torch.randint(0, 11, (17,), generator=generator)
        base_loss = torch.rand(17, generator=generator)
        mask = (torch.rand(17, generator=generator) > 0.4).to(torch.float32)
        mask[0] = 1.0  # guarantee at least one unmasked token
        report = preview_error_gated_loss(logits, targets, base_loss, mask, lambda_value)
        assert report["summary"]["reconstruction_matches_trainer_bit_for_bit"] is True


def test_all_correct_batch_gives_zero_extra_term_with_zero_denominator_reported():
    logits = torch.tensor([[4.0, 0.0], [0.0, 2.0], [1.0, 0.0]], dtype=torch.float32)
    targets = torch.tensor([0, 1, 0], dtype=torch.long)
    base_loss = torch.tensor([0.5, 0.0, 1.5], dtype=torch.float32)
    mask = torch.ones(3, dtype=torch.float32)
    report = preview_error_gated_loss(logits, targets, base_loss, mask, gated_coefficient_lambda=3.0)
    summary = report["summary"]
    assert summary["gated_denominator_wrong_unmasked_token_count"] == 0  # reported as zero rows, not hidden
    assert summary["gated_term_is_empty_subset_zero"] is True
    assert summary["gated_term_unweighted"] == 0.0
    assert summary["gated_term_weighted"] == 0.0
    assert not math.isnan(summary["total"])
    assert summary["total"] == pytest.approx((0.5 + 0.0 + 1.5) / 3.0, rel=1e-6)
    assert all(row["gated_contribution"] == 0.0 for row in report["rows"])
    assert all(row["gated_mask"] == 0 for row in report["rows"])


def test_null_versus_zero_base_loss_is_not_conflated():
    # Same logits and mask; one batch has a real 0.0 base loss on the unmasked row, the other has 0.0 on a masked row.
    logits = torch.tensor([[0.0, 1.0], [1.0, 0.0]], dtype=torch.float32)
    targets = torch.tensor([0, 0], dtype=torch.long)
    real_zero_unmasked = preview_error_gated_loss(
        logits, targets, torch.tensor([0.0, 2.0]), torch.tensor([1.0, 1.0]), 0.0
    )
    zero_on_masked_row = preview_error_gated_loss(
        logits, targets, torch.tensor([0.0, 2.0]), torch.tensor([0.0, 1.0]), 0.0
    )
    assert real_zero_unmasked["summary"]["base_denominator_unmasked_token_count"] == 2
    assert real_zero_unmasked["summary"]["base_term"] == pytest.approx(1.0, rel=1e-6)
    assert zero_on_masked_row["summary"]["base_denominator_unmasked_token_count"] == 1
    assert zero_on_masked_row["summary"]["base_term"] == pytest.approx(2.0, rel=1e-6)


@pytest.mark.parametrize(
    "bad_kwargs, message",
    [
        ({"gated_coefficient_lambda": -0.1}, "gated_coefficient_lambda"),
        ({"gated_coefficient_lambda": float("inf")}, "gated_coefficient_lambda"),
        ({"loss_mask": torch.tensor([1.0, 2.0, 1.0, 0.0])}, "loss_mask must contain only 0 and 1"),
        ({"loss_mask": torch.zeros(4)}, "selects no tokens"),
        ({"target_token_ids": torch.tensor([0, 0, 3, 0])}, "target_token_ids must lie"),
        ({"base_loss_per_token": torch.zeros(3)}, "base_loss_per_token must have shape"),
    ],
)
def test_adversarial_inputs_fail_fast(bad_kwargs, message):
    logits, targets, base_loss, mask = _hand_built_batch()
    kwargs = {
        "student_logits": logits,
        "target_token_ids": targets,
        "base_loss_per_token": base_loss,
        "loss_mask": mask,
        "gated_coefficient_lambda": 0.5,
    }
    kwargs.update(bad_kwargs)
    with pytest.raises(ValueError, match=message):
        preview_error_gated_loss(**kwargs)


def test_one_dimensional_logits_and_non_real_lambda_are_rejected():
    logits, targets, base_loss, mask = _hand_built_batch()
    with pytest.raises(ValueError, match="must be \\[tokens, vocabulary\\]"):
        preview_error_gated_loss(logits[0], targets, base_loss, mask, 0.5)
    with pytest.raises(TypeError, match="real number"):
        preview_error_gated_loss(logits, targets, base_loss, mask, True)


def test_reconstruction_divergence_from_trainer_is_raised_not_hidden(monkeypatch):
    logits, targets, base_loss, mask = _hand_built_batch()
    real_trainer = preview_module.error_gated_objective

    def tampered_trainer(**kwargs):
        result = real_trainer(**kwargs)
        result["total"] = result["total"] + 1e-3  # a silent drift in the trainer must be caught
        return result

    monkeypatch.setattr(preview_module, "error_gated_objective", tampered_trainer)
    with pytest.raises(RuntimeError, match="diverged"):
        preview_error_gated_loss(logits, targets, base_loss, mask, 0.5)


def test_preview_does_not_change_model_parameters_gradients_rng_or_inputs():
    torch.manual_seed(7)
    model = torch.nn.Linear(3, 3)
    features = torch.randn(4, 3)
    parameters_before = {name: tensor.clone() for name, tensor in model.state_dict().items()}
    rng_state_before = torch.get_rng_state()
    logits = model(features)  # builds a graph, as a trainer would
    logits_before = logits.detach().clone()
    _, targets, base_loss, mask = _hand_built_batch()
    base_loss_before = base_loss.clone()

    report = preview_error_gated_loss(logits, targets, base_loss, mask, 0.5)

    for name, tensor in model.state_dict().items():
        assert torch.equal(tensor, parameters_before[name]), f"parameter {name} changed"
    assert all(parameter.grad is None for parameter in model.parameters())
    assert torch.equal(torch.get_rng_state(), rng_state_before)
    assert torch.equal(logits.detach(), logits_before)
    assert torch.equal(base_loss, base_loss_before)
    assert report["summary"]["reconstruction_matches_trainer_bit_for_bit"] is True


def test_cli_writes_report_from_fixture(tmp_path):
    logits, targets, base_loss, mask = _hand_built_batch()
    fixture_path = tmp_path / "fixture.json"
    fixture_path.write_text(
        json.dumps(
            {
                "student_logits": logits.tolist(),
                "target_token_ids": targets.tolist(),
                "base_loss_per_token": base_loss.tolist(),
                "loss_mask": mask.tolist(),
                "gated_coefficient_lambda": 0.5,
            }
        ),
        encoding="utf-8",
    )
    out_path = tmp_path / "report.json"
    assert main(["--fixture", str(fixture_path), "--out", str(out_path)]) == 0
    written = json.loads(out_path.read_text(encoding="utf-8"))
    assert written["label"] == "[host]"
    assert written["summary"]["reconstruction_matches_trainer_bit_for_bit"] is True
    assert written["summary"]["gated_denominator_wrong_unmasked_token_count"] == 1


def test_cli_rejects_fixture_missing_keys(tmp_path):
    fixture_path = tmp_path / "bad.json"
    fixture_path.write_text(json.dumps({"student_logits": [[0.0, 1.0]]}), encoding="utf-8")
    with pytest.raises(ValueError, match="missing keys"):
        main(["--fixture", str(fixture_path)])
